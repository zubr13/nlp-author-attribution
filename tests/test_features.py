"""Extractor specs, the vector cache, feature selection and CLI validation."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic import fake_spec

from authorship import cache, config
from authorship.extractors.base import Extractor
from authorship.extractors.stylometrix import StyloMetrixExtractor, book_jobs, stylometrix_spec
from authorship.preprocessing.chunks import Sample, text_key
from authorship.selection import resolve_feature_selection

# Cache folders of the results in results/: a change here means the installed
# packages or extractor settings no longer match the cached vectors.
CACHED_VERSION_IDS = {
    ("en", "book", False): "6442857a2611",
    ("en", "book", True): "cfcb6fcd383b",
    ("en", "chunk", False): "23dbb1b39b74",
    ("uk", "book", False): "33c0924473d6",
    ("uk", "book", True): "29deb4f1f356",
    ("uk", "chunk", False): "b3a6a3075082",
}


@pytest.fixture(scope="module")
def specs():
    return {key: stylometrix_spec(*key) for key in CACHED_VERSION_IDS}


def test_version_ids_match_the_cache(specs):
    assert {key: spec.version_id for key, spec in specs.items()} == CACHED_VERSION_IDS


def test_chunk_spec_has_no_parse_settings(specs):
    assert specs[("en", "chunk", False)].parse is None
    assert specs[("en", "book", True)].parse["normalization"] is not None
    assert specs[("en", "book", False)].parse["normalization"] is None


def test_parse_cache_is_shared_by_raw_and_normalized(specs):
    for lang in ("en", "uk"):
        dirs = {spec.parse_dir for key, spec in specs.items() if key[0] == lang}
        assert len(dirs) == 1


def test_unknown_parse_unit():
    with pytest.raises(ValueError, match="parse must be one of"):
        stylometrix_spec("en", parse="sentence")


def test_version_id_depends_on_params_only():
    a, b = fake_spec(), fake_spec()
    assert a.version_id == b.version_id
    assert fake_spec(schema={"A1": "GROUP_A"}).version_id != a.version_id


def test_vector_store_round_trip(results_dirs):
    spec = fake_spec()
    empty = cache.load_vector_store(spec)
    assert empty.empty and list(empty.columns) == spec.feature_codes
    store = pd.DataFrame(
        [[0.1, np.nan, 3.0], [1.0, 2.0, 0.0]],
        columns=spec.feature_codes,
        index=pd.Index(["k1", "k2"], name="text_sha256"),
    )
    cache.save_vector_store(spec, store)
    pd.testing.assert_frame_equal(cache.load_vector_store(spec), store)
    assert spec.cache_dir.is_relative_to(results_dirs)
    assert (spec.cache_dir / "schema.json").is_file() and (spec.cache_dir / "extractor.json").is_file()


def _sample(author: str, text: str, book: str = "b0", start: int = 0) -> Sample:
    return Sample(author=author, text=text, book=book, path=Path(f"/corpus/{author}/{book}.txt"), start=start, end=start + 2)


def test_cached_features_reads_the_cache_only(results_dirs):
    spec = fake_spec()
    samples = [_sample("x", "one two"), _sample("y", "three four")]
    with pytest.raises(RuntimeError, match="2 of 2 chunks have no vectors"):
        cache.cached_features(spec, samples)

    metrics = pd.DataFrame({"text": ["?", "?"], "A1": [1.0, 2.0], "A2": [3.0, 4.0], "B1": [5.0, 6.0]})
    keys = [text_key(s.text) for s in samples]
    cache.save_vector_store(spec, cache.add_vectors(spec, cache.load_vector_store(spec), keys, metrics))
    df = cache.cached_features(spec, samples[::-1])
    assert df["author"].tolist() == ["y", "x"]
    assert df["A1"].tolist() == [2.0, 1.0]


def test_add_vectors_rejects_another_metric_set():
    spec = fake_spec()
    metrics = pd.DataFrame({"A1": [1.0], "B1": [2.0]})
    with pytest.raises(RuntimeError, match="different metric set"):
        cache.add_vectors(spec, cache.load_vector_store(spec), ["k"], metrics)


def _features_of(texts: list[str]) -> pd.DataFrame:
    """A module-level job function: features from the text lengths."""
    return pd.DataFrame({"A1": [len(t) for t in texts], "A2": [0.0] * len(texts), "B1": [1.0] * len(texts)})


def _no_init() -> None:
    pass


class LengthExtractor:
    """An :class:`Extractor` without StyloMetrix, to test :func:`cache.fill`."""

    def __init__(self, spec):
        self.spec = spec

    def jobs(self, samples, store):
        missing = {text_key(s.text): s.text for s in samples if text_key(s.text) not in store.index}
        return [(list(missing), _features_of, (list(missing.values()),))] if missing else []

    def initializer(self):
        return _no_init, ()


def test_fill_extracts_only_missing_chunks(results_dirs):
    extractor: Extractor = LengthExtractor(fake_spec())
    samples = [_sample("x", "one two"), _sample("y", "three four")]
    cache.fill(extractor, samples[:1], workers=1)
    cache.fill(extractor, samples, workers=1)
    store = cache.load_vector_store(extractor.spec)
    assert store.index.tolist() == [text_key("one two"), text_key("three four")]
    assert cache.cached_features(extractor.spec, samples)["A1"].tolist() == [7.0, 10.0]
    assert extractor.jobs(samples, store) == []


def test_stylometrix_extractor_chooses_jobs_by_parse_unit():
    store = pd.DataFrame()
    samples = [_sample("x", "same text")]
    by_chunk = StyloMetrixExtractor(fake_spec()).jobs(samples, store)
    by_book = StyloMetrixExtractor(fake_spec(parse={"normalization": None})).jobs(samples, store)
    assert by_chunk[0][1].__name__ == "transform_batch"
    assert by_book[0][1].__name__ == "book_vectors"


def test_book_jobs_take_a_repeated_text_from_the_first_book(results_dirs):
    spec = fake_spec(parse={"normalization": None})
    first = _sample("x", "same text", book="a", start=10)
    again = _sample("x", "same text", book="b", start=0)
    other = _sample("x", "other text", book="b", start=2)
    jobs = book_jobs(spec, [again, other, first], cache.load_vector_store(spec))
    windows = {Path(args[0]).stem: args[3] for _, _, args in jobs}
    assert windows == {"a": [(text_key("same text"), 10, 12)], "b": [(text_key("other text"), 2, 4)]}


def test_book_jobs_need_book_parse_settings():
    with pytest.raises(ValueError, match="no book jobs"):
        book_jobs(fake_spec(), [], pd.DataFrame())


def test_feature_selection():
    en = fake_spec("en")
    uk = fake_spec("uk", schema={"A1": "GROUP_A", "C1": "GROUP_C"})
    assert resolve_feature_selection([en, uk], ("GROUP_A",), ()) == {"en": ["A1", "A2"], "uk": ["A1"]}
    assert resolve_feature_selection([en, uk], (), ("GROUP_A",)) == {"en": ["B1"], "uk": ["C1"]}
    assert resolve_feature_selection([en], ("GROUP_A", "B1"), ("A2",)) == {"en": ["A1", "B1"]}


def test_feature_selection_errors():
    en = fake_spec("en")
    with pytest.raises(ValueError, match="neither a feature group nor a feature code"):
        resolve_feature_selection([en], ("GROUP_TYPO",), ())
    with pytest.raises(ValueError, match="leaves no features"):
        resolve_feature_selection([en, fake_spec("uk", schema={"C1": "GROUP_C"})], ("GROUP_A",), ())


@pytest.mark.parametrize("tag", ["no_lexical", "v1.2-test", "A"])
def test_tag_accepts(tag):
    assert config.tag(tag) == tag


@pytest.mark.parametrize("tag", ["", "../up", "a/b", ".hidden", "-x", "x" * 65, "a b"])
def test_tag_rejects(tag):
    with pytest.raises(argparse.ArgumentTypeError):
        config.tag(tag)


def _limits() -> pd.DataFrame:
    return pd.DataFrame({name: [float(os.environ[name])] for name in cache.THREAD_VARIABLES})


def _no_setup() -> None: ...


@pytest.mark.parametrize(("workers", "omp", "want"), [(1, None, {}), (2, None, "4"), (3, None, "2"), (99, None, "1"), (2, "7", "7")])
def test_worker_threads_share_the_cpus(monkeypatch, workers, omp, want):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    for name in cache.THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    if omp:
        monkeypatch.setenv("OMP_NUM_THREADS", omp)
    assert cache.worker_threads(workers) == (want and dict.fromkeys(cache.THREAD_VARIABLES, want))


def test_workers_start_with_the_thread_limit_and_this_process_keeps_its_own(results_dirs, monkeypatch):
    for name in cache.THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(6)), raising=False)
    spec = fake_spec(schema=dict.fromkeys(cache.THREAD_VARIABLES, "THREADS"))

    class Threads:
        def __init__(self):
            self.spec = spec

        def jobs(self, samples, store):
            return [(["chunk"], _limits, ())]

        def initializer(self):
            return _no_setup, ()

    cache.fill(Threads(), [], workers=2)
    assert set(cache.load_vector_store(spec).loc["chunk"]) == {3.0}
    assert not set(cache.THREAD_VARIABLES) & set(os.environ)
