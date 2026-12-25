"""Saved splits, evaluation and the fixed-seed results of the tiny corpus."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from synthetic import TINY_CORPUS, marker_features, write_corpus

from authorship import splits
from sklearn.linear_model import LogisticRegression

from authorship.evaluation import evaluate, model_inputs, nan_report
from authorship.models import BASELINES, FUSIONS, HYBRIDS, MASKED, METHODS, READABLES, BurrowsDelta
from authorship.preprocessing.chunks import build_samples, text_key
from authorship.splits import load_or_build_split

CORPUS_VERSION = "v-test"

# Fixed-seed results of the tiny corpus (length 100, marker features, the
# Random Forest of experiment.py). A change means that chunking, splits or the
# classifier now give different results: check why before updating these.
EXPECTED = {
    "samples": (91, "b53ca10389fb6eea"),
    "within_book": ("d1f85f09c8d2e9d9", [0.894737, 0.888889, 0.777778, 1.0, 1.0], "a1bfd727bcabedde"),
    "cross_book": ("304bb4956e1f8608", [0.948718, 0.923077], "ce4c99e948dc0d54"),
}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


@pytest.fixture
def samples(tiny_corpus):
    corpus, authors = tiny_corpus
    return corpus, build_samples(corpus, authors, 100)


def test_fixed_seed_results(samples):
    corpus, samples = samples
    assert (len(samples), digest([[s.book, s.start] for s in samples])) == EXPECTED["samples"]
    df = marker_features(samples)
    for mode in ("within_book", "cross_book"):
        split = load_or_build_split(mode, "en", 100, samples, corpus, CORPUS_VERSION)
        scores, preds = evaluate(df, split)
        got = (digest(split["chunks"]), [round(s["accuracy"], 6) for s in scores], digest([p["predicted"] for p in preds]))
        assert got == EXPECTED[mode], mode


def test_within_book_split_is_stratified(samples):
    corpus, samples = samples
    split = load_or_build_split("within_book", "en", 100, samples, corpus, CORPUS_VERSION)
    assert split["n_folds"] == splits.N_FOLDS
    folds = pd.DataFrame(split["chunks"]).groupby(["author", "fold"]).size().unstack()
    assert (folds.max(axis=1) - folds.min(axis=1)).max() <= 1


def test_saved_split_is_reused(samples, monkeypatch):
    corpus, samples = samples
    first = load_or_build_split("within_book", "en", 100, samples, corpus, CORPUS_VERSION)
    assert splits.split_path("en", "within_book", 100).is_file()

    def rebuild(*args):
        raise AssertionError("split rebuilt")

    monkeypatch.setattr(splits, "within_book_chunks", rebuild)
    assert load_or_build_split("within_book", "en", 100, samples, corpus, CORPUS_VERSION) == first
    with pytest.raises(AssertionError, match="split rebuilt"):
        load_or_build_split("within_book", "en", 100, samples, corpus, "v-other")
    with pytest.raises(AssertionError, match="split rebuilt"):
        load_or_build_split("within_book", "en", 100, samples[1:], corpus, CORPUS_VERSION)


def test_cross_book_rounds(samples):
    corpus, samples = samples
    split = load_or_build_split("cross_book", "en", 100, samples, corpus, CORPUS_VERSION)
    assert [r["test_books"] for r in split["rounds"]] == [
        {a: f"{a}_{r}" for a in sorted(TINY_CORPUS)} for r in range(2)
    ]
    chunks = pd.DataFrame(split["chunks"])
    assert chunks.loc[chunks["book"] == "carver_2", "test_round"].isna().all()
    assert not chunks["excluded"].any()


def test_cross_book_excludes_reprinted_text(tmp_path, results_dirs):
    corpus = write_corpus(tmp_path / "corpus", TINY_CORPUS)
    (corpus / "carver" / "carver_2.txt").write_text((corpus / "carver" / "carver_0.txt").read_text(encoding="utf-8"))
    samples = build_samples(corpus, set(TINY_CORPUS), 100)
    chunks = pd.DataFrame(load_or_build_split("cross_book", "en", 100, samples, corpus, CORPUS_VERSION)["chunks"])
    excluded = chunks.groupby("book")["excluded"].all()
    assert excluded["carver_0"] and not excluded.drop("carver_0").any()


def _separable(samples):
    rng = np.random.default_rng(0)
    authors = sorted({s.author for s in samples})
    X = np.array([[float(s.author == a) for a in authors] for s in samples]) + rng.normal(0, 0.05, (len(samples), len(authors)))
    df = pd.DataFrame(X, columns=[f"F{i}" for i in range(len(authors))])
    df.insert(0, "author", [s.author for s in samples])
    df.insert(1, "book", [s.book for s in samples])
    return df


@pytest.mark.parametrize("mode", ["within_book", "cross_book"])
def test_evaluate_separable_features(samples, mode):
    corpus, samples = samples
    split = load_or_build_split(mode, "en", 100, samples, corpus, CORPUS_VERSION)
    scores, preds = evaluate(_separable(samples), split)
    assert all(s["accuracy"] == 1.0 and s["macro_f1"] == 1.0 for s in scores)
    assert len(preds) == sum(s["n_test"] for s in scores)


def test_evaluate_leaves_out_nan_rows(samples):
    corpus, samples = samples
    df = _separable(samples)
    df.loc[3, "F0"] = np.nan
    split = load_or_build_split("within_book", "en", 100, samples, corpus, CORPUS_VERSION)
    scores, preds = evaluate(df, split)
    assert sum(s["n_test"] for s in scores) == len(samples) - 1
    assert text_key(samples[3].text) not in {p["text_sha256"] for p in preds}
    assert nan_report(df)["n_nan_dropped"] == 1


@pytest.mark.parametrize("name", sorted(METHODS))
def test_every_method_runs_on_a_saved_split(samples, name):
    """Each registered model on the tiny corpus: its declared input, the same test chunks."""
    corpus, samples = samples
    method = METHODS[name]
    split = load_or_build_split("cross_book", "en", 100, samples, corpus, CORPUS_VERSION)
    texts = np.array([s.text for s in samples], dtype=object)
    df = _separable(samples)
    extra = {name: df[["F0"]].to_numpy() for name in method.extractors}
    scores, preds = evaluate(df, split, method.make, model_inputs(method.input, df, texts, extra))
    assert len(preds) == sum(s["n_test"] for s in scores) == sum(c["test_round"] is not None for c in split["chunks"])
    assert all(s["accuracy"] > 0.5 for s in scores)


def test_the_method_groups_are_the_registry_without_the_random_forest():
    assert {*BASELINES, *FUSIONS, *HYBRIDS, *READABLES, *MASKED} == set(METHODS) - {"random_forest"}
    assert {METHODS[m].input for m in FUSIONS + HYBRIDS + READABLES} == {"blocks"}
    assert [m for m in METHODS if METHODS[m].extractors] == [*HYBRIDS, "readable_neural", "readable_gated"]


@pytest.mark.parametrize("mode", ["within_book", "cross_book"])
def test_fusion_inner_folds_follow_the_outer_split(samples, mode):
    """cross_book: fusion gets the book of each training row; within_book: no books."""
    corpus, samples = samples
    split = load_or_build_split(mode, "en", 100, samples, corpus, CORPUS_VERSION)
    df = _separable(samples)
    seen = []

    class Spy(LogisticRegression):
        def fit(self, X, y):
            seen.append(X.groups)
            return super().fit(X.inputs["features"], y)

        def predict(self, X):
            return super().predict(X.inputs["features"])

    evaluate(df, split, Spy, model_inputs("blocks", df, np.array([s.text for s in samples], dtype=object)))
    assert seen and all((g is None) == (mode == "within_book") for g in seen)


def test_burrows_delta():
    rng = np.random.default_rng(1)
    common = ["the", "of", "and", "a", "to", "in"]

    def text(marker):
        return " ".join(rng.choice(common + [marker] * 4, size=200))

    X = [text("upon") for _ in range(10)] + [text("very") for _ in range(10)]
    y = ["a"] * 10 + ["b"] * 10
    model = BurrowsDelta(n_words=7).fit(X, y)
    assert model.predict([text("upon"), text("very")]).tolist() == ["a", "b"]
