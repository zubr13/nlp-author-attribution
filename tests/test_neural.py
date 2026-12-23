"""The neural extractor with a stand-in encoder: pooling, windows, jobs, and the pipeline on its vectors."""

from __future__ import annotations

import hashlib
import json
import zlib

import numpy as np
import pandas as pd
import pytest

from authorship import cache
from authorship.extractors import neural
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.registry import EXTRACTORS
from authorship.preprocessing.chunks import build_samples, text_key

SIZE = 16


class WordEncoder:
    """One token per word; a token's state depends on the token only, so windows cannot change a mean."""

    def __init__(self, max_tokens: int = 8192):
        self.max_tokens = max_tokens
        self.windows: list[int] = []

    def tokenize(self, text):
        return [zlib.crc32(w.strip("“”.!?").lower().encode()) for w in text.split()]

    def hidden_states(self, tokens):
        self.windows.append(len(tokens))
        return np.stack([np.random.default_rng(t).normal(size=SIZE) for t in tokens]).astype(np.float32)


@pytest.fixture
def spec() -> ExtractorSpec:
    schema = tuple({"code": f"E{i:04d}", "category": "Embedding", "name_en": f"{i}"} for i in range(SIZE))
    return ExtractorSpec("en", {"extractor": "neural", "model": "words"}, schema)


@pytest.fixture
def encoder(monkeypatch) -> WordEncoder:
    stub = WordEncoder()
    monkeypatch.setattr(neural, "load_encoder", lambda lang, device: stub)
    monkeypatch.setattr(neural, "worker_encoder", stub)
    return stub


def test_embedding_is_the_mean_over_tokens(encoder):
    a, b = (encoder.hidden_states(encoder.tokenize(w))[0] for w in ("one", "two"))
    np.testing.assert_allclose(neural.embed(encoder, "one two one"), (2 * a.astype(float) + b) / 3)


def test_long_chunks_are_windowed_and_weighted_by_tokens():
    text = " ".join(f"w{i}" for i in range(25))
    short = WordEncoder(max_tokens=12)  # 10 tokens and the two special ones
    np.testing.assert_allclose(neural.embed(short, text), neural.embed(WordEncoder(), text))
    assert short.windows == [10, 10, 5]


def test_a_chunk_without_tokens_gets_nan_features(encoder):
    frame = neural.embed_chunks(["", "word"], [f"E{i:04d}" for i in range(SIZE)])
    assert frame.isna().all(axis=1).tolist() == [True, False]
    assert set(frame.dtypes) == {np.dtype("float32")}


def test_the_cache_fills_and_resumes(tiny_corpus, spec, encoder):
    root, authors = tiny_corpus
    samples = build_samples(root, authors, 100)
    extractor = neural.NeuralExtractor(spec)
    cache.fill(extractor, samples[:10], workers=1)
    first = cache.load_vector_store(spec)
    cache.fill(extractor, samples, workers=1)
    store = cache.load_vector_store(spec)
    assert set(store.index) == {text_key(s.text) for s in samples}
    pd.testing.assert_frame_equal(store.loc[first.index], first)
    assert extractor.jobs(samples, store) == []
    assert cache.cached_features(spec, samples).shape == (len(samples), SIZE + 2)


def test_jobs_take_the_longest_chunks_first(tiny_corpus, spec):
    root, authors = tiny_corpus
    samples = build_samples(root, authors, 100) + build_samples(root, authors, 300)
    jobs = neural.NeuralExtractor(spec).jobs(samples, cache.load_vector_store(spec))
    lengths = [len(text) for _, _, (texts, _) in jobs for text in texts]
    assert lengths == sorted(lengths, reverse=True)
    assert all(len(keys) <= neural.JOB_CHUNKS for keys, _, _ in jobs)


def test_the_spec_names_the_pinned_model():
    spec = EXTRACTORS["neural"].spec("uk", "book", False)
    assert spec == EXTRACTORS["neural"].spec("uk", "book", True)
    source = neural.ENCODERS["uk"]
    assert (spec.params["model"], spec.params["revision"]) == (source.repository, source.revision)
    assert len(source.revision) == 40 and len(spec.feature_codes) == source.hidden_size
    json.dumps(spec.record())


def test_a_changed_model_file_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_bytes(b"{}")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repository, name, revision: str(path))
    good = neural.EncoderSource("a/b", "0" * 40, SIZE, 512, {"config.json": hashlib.sha256(b"{}").hexdigest()})
    assert neural.download(good) == {"config.json": path}
    path.write_bytes(b"{ }")
    with pytest.raises(RuntimeError, match="config.json: SHA-256"):
        neural.download(good)
