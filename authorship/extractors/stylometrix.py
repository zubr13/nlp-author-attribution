"""StyloMetrix features on spaCy transformer parses.

``parse="book"`` (default) cuts every chunk out of a parse of its book
(:mod:`authorship.extractors.book_parse`); ``parse="chunk"`` parses every
chunk on its own, in batches. Workers run spaCy on the CPU or the GPU (CUDA or
Apple MPS); the features are identical on both.
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from authorship import logs, paths
from authorship.extractors.base import ExtractorSpec, Job
from authorship.extractors.book_parse import (
    PARSE_SEGMENT_WORDS,
    PARSE_SNAP_WORDS,
    SENTENCE_END,
    book_text,
    chunk_doc,
    parse_segment,
)
from authorship.preprocessing import textnorm
from authorship.preprocessing.chunks import Sample, text_key

SPACY_MODELS = {"en": "en_core_web_trf", "uk": "uk_core_news_trf"}
SM_LANGS = {"en": "en", "uk": "ukr"}
PARSE_UNITS = ("book", "chunk")
EXTRACT_BATCH = 16

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StyloMetrixSpec(ExtractorSpec):
    @property
    def parse(self) -> dict | None:
        """Book-segment parse settings, or None when every chunk is parsed on its own."""
        return self.params.get("parse")

    @property
    def parse_dir(self) -> Path:
        """Cache of parsed book segments, shared by raw and normalized texts."""
        parser = {k: self.params[k] for k in ("stylometrix_version", "spacy_version", "spacy_model", "spacy_model_version")}
        blob = json.dumps(parser, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(blob, usedforsecurity=False).hexdigest()[:12]
        return paths.PARSES_DIR / self.lang / f"{self.params['spacy_model']}-{digest}"


def stylometrix_spec(lang: str, parse: str = "book", normalize: bool = False) -> StyloMetrixSpec:
    """Spec read from installed packages and the StyloMetrix metric registry.

    Custom metrics must be defined before this is called, so that they are
    part of the registry and therefore of the version id.

    ``parse="book"`` slices each chunk out of a parse of its book (see
    :func:`book_vectors`). A chunk's vector then depends on the text around
    it, which differs between raw and normalized books, so ``normalize`` is
    part of that spec. ``parse="chunk"`` parses every chunk on its own; its
    vectors depend on the chunk text only, and raw and normalized chunks share
    one store.
    """
    from importlib.metadata import version

    import spacy
    from stylo_metrix.structures import Lang

    model = SPACY_MODELS[lang]
    metrics = list(Lang.get_language(SM_LANGS[lang]).get_metrics())
    params: dict[str, Any] = {
        "extractor": "stylometrix",
        "stylometrix_version": version("stylo-metrix"),
        "spacy_version": spacy.__version__,
        "spacy_model": model,
        "spacy_model_version": spacy.util.get_package_version(model),
        "metrics": [m.code for m in metrics],
    }
    if parse == "book":
        params["parse"] = {
            "unit": "book_segments",
            "segment_words": PARSE_SEGMENT_WORDS,
            "snap_words": PARSE_SNAP_WORDS,
            "sentence_end": SENTENCE_END.pattern,
            "normalization": textnorm.describe() if normalize else None,
        }
    elif parse != "chunk":
        raise ValueError(f"parse must be one of {PARSE_UNITS}, got {parse!r}")
    schema = tuple(
        {"code": m.code, "category": m.category.__name__, "name_en": m.name_en}
        for m in metrics
    )
    return StyloMetrixSpec(lang=lang, params=params, schema=schema)


# ---------------------------------------------------------------------------
# Loading StyloMetrix, in this process or in each worker
# ---------------------------------------------------------------------------


def use_device(device: str) -> str:
    """Put spaCy on the GPU (CUDA or Apple MPS) unless ``device`` is "cpu".

    Must run before the model is loaded. "auto" falls back to the CPU; the
    features are identical on both.
    """
    if device == "cpu":
        return "cpu"
    import spacy

    if device == "gpu":
        spacy.require_gpu()
        return "gpu"
    return "gpu" if spacy.prefer_gpu() else "cpu"


def load_stylometrix(lang: str, device: str = "cpu"):
    import spacy

    used = use_device(device)
    import stylo_metrix as sm

    log.info("loading spaCy model %s (%s) ...", SPACY_MODELS[lang], used)
    nlp = spacy.load(SPACY_MODELS[lang])
    log.info("initialising StyloMetrix(lang=%s)", SM_LANGS[lang])
    return sm.StyloMetrix(lang=SM_LANGS[lang], nlp=nlp)


# The StyloMetrix instance of this process, set by init_worker.
worker_stylo: Any = None


def init_worker(lang: str, device: str) -> None:
    global worker_stylo
    logs.setup()
    os.environ["TQDM_DISABLE"] = "1"
    worker_stylo = load_stylometrix(lang, device)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def transform_batch(texts: list[str]) -> pd.DataFrame:
    return worker_stylo.transform(texts)


def book_vectors(path: str, normalize: bool, parse_dir: str, windows: list[tuple[str, int, int]]) -> pd.DataFrame:
    """StyloMetrix values for the chunks ``(text_sha256, start, end)`` of one book.

    Every segment the chunks touch is parsed once (or read from the parse
    cache); each chunk is then cut out of the parse and only the StyloMetrix
    pipe runs on it.
    """
    stylo = worker_stylo
    nlp = stylo.nlp
    sm_pipe = nlp.get_pipe("stylo_metrix")
    book = book_text(path, normalize)
    segments: dict[int, Any] = {}

    def segment_doc(s: int):
        if s not in segments:
            text = book.text(*book.segment_words(s))
            segments[s] = parse_segment(nlp, text, Path(parse_dir)) if text else None
        return segments[s]

    rows = []
    for key, start, end in windows:
        if text_key(book.text(*book.words_in(start, end))) != key:
            raise RuntimeError(f"{path} [{start}, {end}) is not the chunk {key}")
        doc = chunk_doc(nlp, book, start, end, segment_doc)
        try:  # as StyloMetrix.transform: a failing chunk gets NaN features
            doc = sm_pipe(doc)
            rows.append([doc._.metrics[m][0] for m in stylo._metrics])
        except Exception:
            rows.append([np.nan] * len(stylo._metrics))
    return pd.DataFrame(rows, columns=[m.code for m in stylo._metrics])


def chunk_jobs(samples: list[Sample], store: pd.DataFrame) -> list[Job]:
    """Batches of chunk texts, each parsed on its own."""
    keyed = {text_key(s.text): s.text for s in samples}
    missing = [k for k in keyed if k not in store.index]
    batches = [missing[i : i + EXTRACT_BATCH] for i in range(0, len(missing), EXTRACT_BATCH)]
    return [(keys, transform_batch, ([keyed[k] for k in keys],)) for keys in batches]


def book_jobs(spec: StyloMetrixSpec, samples: list[Sample], store: pd.DataFrame) -> list[Job]:
    """One job per book with missing chunks, largest first.

    A text found in several places (reprinted stories) is taken from the
    first one in (book path, start) order, so its vector is reproducible.
    """
    if spec.parse is None:
        raise ValueError(f"{spec.cache_dir.name} parses every chunk on its own; it has no book jobs")
    normalize = spec.parse["normalization"] is not None
    seen = set(store.index)
    windows: dict[Path, list[tuple[str, int, int]]] = {}
    for s in sorted(samples, key=lambda s: (str(s.path), s.start, s.end)):
        key = text_key(s.text)
        if key not in seen:
            seen.add(key)
            windows.setdefault(s.path, []).append((key, s.start, s.end))
    order = sorted(windows, key=lambda p: -sum(e - s for _, s, e in windows[p]))
    return [
        ([k for k, _, _ in windows[p]], book_vectors, (str(p), normalize, str(spec.parse_dir), windows[p]))
        for p in order
    ]


@dataclass(frozen=True)
class StyloMetrixExtractor:
    """The :class:`~authorship.extractors.base.Extractor` for StyloMetrix, on ``device``."""

    spec: StyloMetrixSpec
    device: str = "cpu"

    def jobs(self, samples: list[Sample], store: pd.DataFrame) -> list[Job]:
        return book_jobs(self.spec, samples, store) if self.spec.parse else chunk_jobs(samples, store)

    def initializer(self) -> tuple[Callable[..., None], tuple]:
        return init_worker, (self.spec.lang, self.device)
