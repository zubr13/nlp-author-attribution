"""Neural features: mean-pooled chunk embeddings from a pretrained encoder.

A chunk's vector is the mean of the encoder's last hidden states over its
tokens (without the special ones). A chunk longer than the encoder's context
is cut into windows, and the mean is taken over the tokens of all of them.
Nothing is fine-tuned, so no label of the corpus reaches the features.

Every chunk goes through the encoder on its own, without padding: a vector
then does not depend on which other chunks were missing from the cache.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from authorship import logs
from authorship.extractors.base import ExtractorSpec, Job
from authorship.preprocessing.chunks import Sample, text_key

JOB_CHUNKS = 8  # chunks per job; the cache can only be saved between jobs
# Autocast of the matrix products; the rest stays float32. About 2.3 times
# faster than float32 on a CPU with AMX (ADR 0025).
PRECISION = "bfloat16"

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncoderSource:
    """A model on the Hugging Face Hub, pinned to a commit and to the content of its files."""

    repository: str
    revision: str
    hidden_size: int
    max_tokens: int  # of one window, special tokens included
    files: dict[str, str]  # file name -> SHA-256


ENCODERS: dict[str, EncoderSource] = {
    "uk": EncoderSource(
        repository="Goader/modern-liberta-large",
        revision="06f229dccb0a7d9e3d47256fb3818425abca44da",
        hidden_size=1024,
        max_tokens=8192,
        files={
            "config.json": "158f8935ff835b11798e5187fef6cb6eea8bcba2bdf4d69d68c7fe1c9cdb02c1",
            "spm.model": "8c9699b255aa5ddd6575f1f3834454778153ebb60f957ac139d7b1685865e5e7",
            "pytorch_model.bin": "925987dfefde0c98fd3102a0d6460e94deef0ae581f1a3071e2b08e86ceca909",
        },
    ),
}


def neural_spec(lang: str) -> ExtractorSpec:
    """Everything the embeddings of ``lang`` depend on; one feature per hidden dimension."""
    from importlib.metadata import version

    source = ENCODERS[lang]
    params: dict[str, Any] = {
        "extractor": "neural",
        "model": source.repository,
        "revision": source.revision,
        "files": source.files,
        "max_tokens": source.max_tokens,
        "pooling": "mean",
        "precision": PRECISION,
        "transformers_version": version("transformers"),
        "sentencepiece_version": version("sentencepiece"),
        "torch_version": version("torch").split("+")[0],
    }
    schema = tuple(
        {"code": f"E{i:04d}", "category": "Embedding", "name_en": f"Embedding dimension {i}"}
        for i in range(source.hidden_size)
    )
    return ExtractorSpec(lang=lang, params=params, schema=schema)


# ---------------------------------------------------------------------------
# The encoder, in this process or in each worker
# ---------------------------------------------------------------------------


class Encoder(Protocol):
    max_tokens: int  # of one window, special tokens included

    def tokenize(self, text: str) -> list[int]:
        """Token ids of ``text``, without special tokens."""
        ...

    def hidden_states(self, tokens: Sequence[int]) -> np.ndarray:
        """Last hidden state of each of ``tokens`` (one window), without those of the special tokens."""
        ...


def download(source: EncoderSource) -> dict[str, Path]:
    """The files of ``source`` from the local Hugging Face cache or the Hub, with their checksums verified."""
    from huggingface_hub import hf_hub_download

    paths = {}
    for name, expected in source.files.items():
        path = Path(hf_hub_download(source.repository, name, revision=source.revision))
        with path.open("rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != expected:
            raise RuntimeError(f"{source.repository}/{name}: SHA-256 {found}, expected {expected}")
        paths[name] = path
    return paths


def torch_device(device: str) -> str:
    """The torch device of ``--device``; "auto" takes a GPU (CUDA or Apple MPS) if there is one."""
    import torch

    if device == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    if device == "gpu":
        raise RuntimeError("--device gpu: torch finds no GPU")
    return "cpu"


class HubEncoder:
    """The encoder of an :class:`EncoderSource`, run by ``transformers``.

    The model's repository ships its own tokenizer code. It is not run
    (``trust_remote_code`` stays off): it only wraps SentencePiece and adds
    ``<cls>`` and ``<sep>``, which is done here.
    """

    def __init__(self, source: EncoderSource, device: str):
        import sentencepiece
        from transformers import AutoModel

        files = download(source)
        self.max_tokens = source.max_tokens
        self.device = torch_device(device)
        self.pieces = sentencepiece.SentencePieceProcessor(model_file=str(files["spm.model"]))
        self.cls, self.sep = self.pieces.PieceToId("<cls>"), self.pieces.PieceToId("<sep>")
        model, info = AutoModel.from_pretrained(files["config.json"].parent, dtype="float32", output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"{source.repository}: weights missing for {sorted(info['missing_keys'])[:5]}")
        self.model = model.to(self.device).eval()

    def tokenize(self, text: str) -> list[int]:
        return self.pieces.Encode(text)

    def hidden_states(self, tokens: Sequence[int]) -> np.ndarray:
        import torch

        ids = torch.tensor([[self.cls, *tokens, self.sep]], device=self.device)
        autocast = torch.autocast(torch.device(self.device).type, dtype=getattr(torch, PRECISION))
        with torch.inference_mode(), autocast:
            states = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        return states[0, 1:-1].float().cpu().numpy()


def load_encoder(lang: str, device: str) -> Encoder:
    source = ENCODERS[lang]
    log.info("loading %s (%s) ...", source.repository, device)
    return HubEncoder(source, device)


# The encoder of this process, set by init_worker.
worker_encoder: Any = None


def init_worker(lang: str, device: str) -> None:
    global worker_encoder
    logs.setup()
    worker_encoder = load_encoder(lang, device)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def embed(encoder: Encoder, text: str) -> np.ndarray:
    """Mean hidden state over all tokens of ``text``; NaN if it has none."""
    tokens = encoder.tokenize(text)
    if not tokens:
        return np.array([np.nan])
    size = encoder.max_tokens - 2  # room for <cls> and <sep>
    total = sum(
        encoder.hidden_states(tokens[i : i + size]).sum(axis=0, dtype=np.float64) for i in range(0, len(tokens), size)
    )
    return total / len(tokens)


def embed_chunks(texts: list[str], codes: list[str]) -> pd.DataFrame:
    rows = np.empty((len(texts), len(codes)), dtype=np.float32)
    for row, text in zip(rows, texts, strict=True):
        row[:] = embed(worker_encoder, text)
    return pd.DataFrame(rows, columns=codes)


@dataclass(frozen=True)
class NeuralExtractor:
    """The :class:`~authorship.extractors.base.Extractor` for embeddings, on ``device``."""

    spec: ExtractorSpec
    device: str = "cpu"

    def jobs(self, samples: list[Sample], store: pd.DataFrame) -> list[Job]:
        """Missing chunks, longest first, so that workers finish together."""
        texts = {text_key(s.text): s.text for s in samples}
        missing = sorted((k for k in texts if k not in store.index), key=lambda k: (-len(texts[k]), k))
        batches = [missing[i : i + JOB_CHUNKS] for i in range(0, len(missing), JOB_CHUNKS)]
        return [(keys, embed_chunks, ([texts[k] for k in keys], self.spec.feature_codes)) for keys in batches]

    def initializer(self) -> tuple[Callable[..., None], tuple]:
        return init_worker, (self.spec.lang, self.device)
