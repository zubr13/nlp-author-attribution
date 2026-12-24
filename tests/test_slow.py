"""Checks that need the spaCy transformer models or the local feature cache.

Run with ``pytest -m slow``. The cached-results test skips when
``results/features/`` has not been built on this machine.
"""

import json

import numpy as np
import pandas as pd
import pytest

from authorship import paths, splits, stats
from authorship.cache import cached_features
from authorship.corpus import CORPORA
from authorship.corpus.manifest import current_corpus_version
from authorship.evaluation import evaluate
from authorship.extractors import book_parse, neural, stylometrix
from authorship.models import METHODS, random_forest
from authorship.preprocessing.chunks import build_samples, text_key
from authorship.runs import classification, common, explain

pytestmark = pytest.mark.slow

# One parse segment each (fewer than PARSE_SEGMENT_WORDS words), with the
# quotes StyloMetrix replaces before parsing.
BOOKS = {
    "en": (
        "“I have no doubt,” said the doctor, “that the letter was written at night.” She did not answer.\n"
        "The rain had stopped, and the road to the old house was quiet. He’d waited for an hour by the door,\n"
        "reading the same page again and again! Was it fear, or only the cold? Nobody could tell him.\n"
        "At last the lamp went out — and the house was dark.\n"
    ),
    "uk": (
        "«Ти знову запізнився», — сказала мати. Він усміхнувся й відповів: “Дорога була довга, а сніг падав\n"
        "цілий день.” У хаті пахло хлібом, і п’ять свічок горіло на столі. Батько мовчав… Потім підвівся,\n"
        "підійшов до вікна й довго дивився на темне поле. Чи знав він, що завтра все зміниться? Ніхто не\n"
        "питав. Лише собака гавкнув за ворітьми, і знову стало тихо.\n"
    ),
}


@pytest.fixture(scope="module", params=sorted(BOOKS))
def stylo(request):
    return request.param, stylometrix.load_stylometrix(request.param, "cpu")


@pytest.mark.parametrize("normalize", [False, True])
def test_book_slice_matches_chunk_parse(stylo, normalize, tmp_path, monkeypatch):
    """A chunk that is a whole segment gets the vector of parsing the chunk alone."""
    lang, model = stylo
    raw = BOOKS[lang]
    path = tmp_path / "book.txt"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setattr(stylometrix, "worker_stylo", model)
    book = book_parse.book_text(str(path), normalize)
    assert len(book.bounds) == 2
    text = book.text(0, len(book.words))
    assert ("“" in text) != normalize

    got = stylometrix.book_vectors(str(path), normalize, str(tmp_path / "parses"), [(text_key(text), 0, len(raw.split()))])
    want = model.transform([text])[got.columns]
    np.testing.assert_allclose(got.to_numpy(float), want.to_numpy(float), rtol=1e-12, equal_nan=True)
    book_parse.book_text.cache_clear()


RESULTS = {"within_book": paths.RESULTS_DIR / "all_results.csv", "cross_book": paths.RESULTS_DIR / "all_results_cross_book.csv"}


@pytest.mark.parametrize("length", [100, 1000, 3000])
@pytest.mark.parametrize("mode", sorted(RESULTS))
@pytest.mark.parametrize("lang", sorted(CORPORA))
def test_cached_features_reproduce_saved_results(lang, mode, length):
    """The Random Forest on the cached vectors and saved splits gives the committed scores."""
    check_saved_results(stylometrix.stylometrix_spec(lang), mode, length, RESULTS[mode], random_forest)


@pytest.mark.parametrize("length", [100, 1000, 3000])
@pytest.mark.parametrize("mode", sorted(RESULTS))
def test_cached_embeddings_reproduce_saved_results(mode, length):
    """The same for logistic regression on the neural embeddings."""
    saved = paths.RESULTS_DIR / "neural" / "baselines" / "logreg" / RESULTS[mode].name
    check_saved_results(neural.neural_spec("uk"), mode, length, saved, METHODS["logreg"].make)


@pytest.mark.parametrize("method", ["hybrid_weighted", "readable_gated"])
@pytest.mark.parametrize("mode", sorted(RESULTS))
def test_both_caches_reproduce_the_saved_hybrid(mode, method, length=300):
    """The hybrid reads StyloMetrix and neural vectors of the same chunks, and the chunk texts."""
    spec, extra = stylometrix.stylometrix_spec("uk"), common.extra_specs([method], "uk", "book", False)
    for s in (spec, *extra.values()):
        if not (s.cache_dir / "vectors.parquet").is_file():
            pytest.skip(f"no feature cache {s.cache_dir.name}; run experiment.py first")
    results, _ = classification.run_language(
        mode, spec, CORPORA["uk"], [length], current_corpus_version(), [method], extra=extra
    )
    saved = pd.read_csv(paths.RESULTS_DIR / "baselines" / method / RESULTS[mode].name)
    saved = saved[saved["length"] == length]
    got = pd.DataFrame(results[method].scores)
    np.testing.assert_allclose(got[["accuracy", "macro_f1"]], saved[["accuracy", "macro_f1"]], rtol=1e-12)


def test_committed_explanations_are_of_the_committed_predictions():
    """``results/explain/`` explains the saved predictions, and its summaries follow from its tables."""
    decisions = pd.read_csv(paths.EXPLAIN_DIR / "decisions.csv")
    for method, column in (("readable_gated", "first"), ("readable", "readable")):
        saved = pd.read_csv(paths.RESULTS_DIR / "baselines" / method / "predictions_cross_book.csv")
        keys = ["length", "round", "text_sha256"]
        both = decisions.merge(saved, on=keys, validate="one_to_one")
        assert len(both) == len(decisions) == len(saved) and (both[column] == both["predicted"]).all()
    pd.testing.assert_frame_equal(explain.summary(decisions, stats.LENGTH_GROUPS), pd.read_csv(paths.EXPLAIN_DIR / "summary.csv"))
    removal = pd.read_csv(paths.EXPLAIN_DIR / "removal.csv")
    pd.testing.assert_frame_equal(explain.removal_summary(removal), pd.read_csv(paths.EXPLAIN_DIR / "removal_summary.csv"))


def check_saved_results(spec, mode, length, path, make_model):
    lang = spec.lang
    if not (spec.cache_dir / "vectors.parquet").is_file():
        pytest.skip(f"no feature cache {spec.cache_dir.name}; run experiment.py first")
    corpus = CORPORA[lang]
    samples = build_samples(corpus.root, corpus.authors, length)
    split = json.loads(splits.split_path(lang, mode, length).read_text(encoding="utf-8"))
    assert split["corpus_version"] == current_corpus_version()
    assert [c["text_sha256"] for c in split["chunks"]] == [text_key(s.text) for s in samples]

    scores, _ = evaluate(cached_features(spec, samples), split, make_model)
    saved = pd.read_csv(path)
    saved = saved[(saved["language"] == lang) & (saved["length"] == length)]
    np.testing.assert_allclose([s["accuracy"] for s in scores], saved["accuracy"], rtol=1e-12)
    np.testing.assert_allclose([s["macro_f1"] for s in scores], saved["macro_f1"], rtol=1e-12)
