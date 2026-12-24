"""Both commands run one pipeline: the same files, splits, feature selection and records for every method."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from synthetic import MARKERS, TINY_CORPUS, fake_spec, marker_features, write_corpus

from authorship import cache, paths
from authorship.corpus import Corpus
from authorship.extractors import registry
from authorship.extractors.neural import NeuralExtractor
from authorship.models import METHODS, Method
from authorship.preprocessing.chunks import build_samples, text_key
from authorship.runs import baselines, classification, common, experiment, explain, importance

CODES = [f"F_{m}" for m in MARKERS]
SPEC = fake_spec("en", {code: "GROUP_A" if i < 4 else "GROUP_B" for i, code in enumerate(CODES)})


@pytest.fixture
def project(tmp_path, results_dirs, monkeypatch):
    """The tiny corpus as the English one, with cached marker features; every output under ``tmp_path``."""
    root = write_corpus(tmp_path / "corpus", TINY_CORPUS)
    corpus = Corpus("en", "english", root, frozenset(TINY_CORPUS))
    monkeypatch.setitem(classification.CORPORA, "en", corpus)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "RESULTS_DIR", results_dirs)
    monkeypatch.setattr(paths, "NORMALIZED_DIR", results_dirs / "normalized")
    monkeypatch.setattr(paths, "FEATURE_SETS_DIR", results_dirs / "feature_sets")
    for module in (experiment, baselines):
        monkeypatch.setattr(module, "corpus_state", lambda: {"corpus_version": "v-test"})
    samples = build_samples(root, set(TINY_CORPUS), 100)
    vectors = marker_features(samples)[CODES]
    vectors.index = pd.Index([text_key(s.text) for s in samples], name="text_sha256")
    cache.save_vector_store(SPEC, vectors)
    return results_dirs


def options(**values) -> argparse.Namespace:
    return argparse.Namespace(**{
        "mode": "both", "lengths": [100], "normalize": False, "tag": None, "extractor": "stylometrix", "features": [], "exclude_features": [],
        "mlflow": False, "workers": 1, "parse": "book", "device": "cpu", "methods": ["logreg", "char_svm", "fusion_mean"],
    } | values)


def record(folder, mode="cross_book") -> dict:
    return json.loads((folder / f"run_{mode}.json").read_text(encoding="utf-8"))


def test_experiment_writes_the_random_forest_and_each_language(project):
    assert experiment.run(options(), [SPEC], {"en": None}, {"script": "experiment.py"}) == 0
    for mode, suffix in (("within_book", ""), ("cross_book", "_cross_book")):
        outputs = [f"english{suffix}.csv", f"all_results{suffix}.csv", f"predictions{suffix}.csv"]
        written = record(project, mode)
        assert written["outputs"] == outputs and all((project / o).is_file() for o in outputs)
        assert written["method"] == "random_forest" and written["mode"] == mode
        assert written["settings"]["classifier"]["n_estimators"] == 300
        assert (project / outputs[0]).read_bytes() == (project / outputs[1]).read_bytes()
        assert written["data_quality"]["en"][0]["n_samples"] > 0


def test_every_method_is_tested_on_the_chunks_of_the_random_forest(project):
    experiment.run(options(), [SPEC], {"en": None}, {})
    baselines.run(options(), [SPEC], {"en": None}, {})
    keys = ["mode", "language", "length", "fold", "round", "text_sha256", "book", "author"]
    for name in ("predictions.csv", "predictions_cross_book.csv"):
        rf = pd.read_csv(project / name)
        for method in options().methods:
            pd.testing.assert_frame_equal(rf[keys], pd.read_csv(project / "baselines" / method / name)[keys])
    assert record(project / "baselines" / "logreg")["settings"]["model"]["steps"][-1]["class"] == "LogisticRegression"


def test_a_feature_selection_works_for_every_method_that_reads_features(project, monkeypatch):
    """The ablation reaches the model of a baseline and the feature block of a fusion, and has its own folder."""
    selected: dict[str, list[str] | None] = {"en": CODES[:4]}
    args = options(tag="only_a", features=["GROUP_A"], mode="cross_book", methods=["logreg", "fusion_mean"])
    widths = []
    evaluate = classification.evaluate

    def spy(df, split, make_model, inputs):
        widths.append((df.shape[1] - 2, None if inputs is None else inputs.inputs["features"].shape[1]))
        return evaluate(df, split, make_model, inputs)

    monkeypatch.setattr(classification, "evaluate", spy)
    baselines.run(args, [SPEC], selected, {})
    assert widths == [(4, None), (4, 4)]
    folder = project / "feature_sets" / "only_a" / "baselines"
    assert record(folder / "logreg")["feature_set"]["features"] == selected
    assert json.loads((folder / "feature_set.json").read_text())["include"] == ["GROUP_A"]
    assert not (project / "baselines").exists() and not (project / "feature_sets" / "only_a" / "feature_set.json").exists()


def test_a_new_method_is_one_registry_entry(project, monkeypatch):
    monkeypatch.setitem(METHODS, "nearest", Method(METHODS["logreg"].make, "features", "Nearest"))
    baselines.run(options(methods=["nearest"]), [SPEC], {"en": None}, {})
    assert record(project / "baselines" / "nearest")["method"] == "nearest"


@pytest.fixture
def neural(project, monkeypatch):
    """A second extractor's cache of the same chunks, its rows in another order: each vector names its chunk."""
    spec = fake_spec("en", {"N0": "neural", "N1": "neural"}, {"unit": "none"})
    monkeypatch.setitem(registry.EXTRACTORS, "neural", registry.Entry(lambda *a: spec, NeuralExtractor, ("en",)))
    samples = build_samples(paths.ROOT / "corpus", set(TINY_CORPUS), 100)[::-1]
    vectors = pd.DataFrame({"N0": [float(int(text_key(s.text)[:6], 16)) for s in samples], "N1": 0.0})
    vectors.index = pd.Index([text_key(s.text) for s in samples], name="text_sha256")
    cache.save_vector_store(spec, vectors)
    return spec


def test_a_hybrid_reads_the_vectors_of_both_extractors(project, neural, monkeypatch):
    evaluate = classification.evaluate

    def spy(df, split, make_model, inputs):
        hashes = [int(c["text_sha256"][:6], 16) for c in split["chunks"]]
        assert inputs.inputs["features"].shape[1] == len(CODES) and inputs.inputs["neural"][:, 0].tolist() == hashes
        return evaluate(df, split, make_model, inputs)

    monkeypatch.setattr(classification, "evaluate", spy)
    baselines.run(options(mode="cross_book", methods=["hybrid_mean"]), [SPEC], {"en": None}, {})
    written = record(project / "baselines" / "hybrid_mean")
    assert written["extractors"]["en"]["version_id"] == SPEC.version_id
    assert written["extra_extractors"]["neural"]["en"]["version_id"] == neural.version_id
    assert [b["input"] for b in written["settings"]["model"]["blocks"]] == ["text", "features", "neural"]


def test_nan_vectors_of_a_second_extractor_are_an_error(project, neural):
    store = cache.load_vector_store(neural)
    store.iloc[0, 1] = float("nan")
    cache.save_vector_store(neural, store)
    with pytest.raises(ValueError, match="NaN vectors"):
        baselines.run(options(mode="cross_book", methods=["hybrid_mean"]), [SPEC], {"en": None}, {})


def test_importance_of_a_hybrid_covers_every_block_and_group(project, neural, monkeypatch):
    monkeypatch.setattr(paths, "IMPORTANCE_DIR", project / "importance")
    monkeypatch.setattr(importance, "corpus_state", lambda: {"corpus_version": "v-test"})
    monkeypatch.setattr(importance, "stylometrix_spec", lambda *a: SPEC)
    monkeypatch.setitem(importance.CORPORA, "en", classification.CORPORA["en"])
    args = options(mode="cross_book", only="en", method="hybrid_weighted")
    assert importance.run(args, {}) == 0
    folder = project / "importance" / "cross_book" / "hybrid_weighted"
    table = pd.read_csv(folder / "block_importance_en.csv")
    first = table[table["round"] == table["round"].min()]
    assert first["block"].tolist() == ["char_svm", "logreg", "logreg", "logreg", "neural_logreg"]
    assert first["group"].fillna("").tolist() == ["", "", "GROUP_A", "GROUP_B", ""]
    assert first["weight"].sum() == pytest.approx(1.0)
    ignored = table[table["weight"] == 0]
    assert (ignored["changed"] == 0).all() and table["changed"].between(0, 1).all()

    baselines.run(options(mode="cross_book", methods=["hybrid_weighted"]), [SPEC], {"en": None}, {})
    scores = pd.read_csv(project / "baselines" / "hybrid_weighted" / "all_results_cross_book.csv")
    assert table.groupby("round")["full_accuracy"].first().tolist() == scores["accuracy"].tolist()
    assert json.loads((folder / "run_en.json").read_text())["extra_extractors"]["neural"]["en"]["version_id"] == neural.version_id


def test_a_length_without_samples_is_skipped(project, monkeypatch):
    chunks = common.chunks
    monkeypatch.setattr(common, "chunks", lambda c, length, n=False: chunks(c, length, n) if length == 100 else ([], []))
    baselines.run(options(lengths=[100, 9000], methods=["logreg"]), [SPEC], {"en": None}, {})
    assert set(pd.read_csv(project / "baselines" / "logreg" / "all_results.csv")["length"]) == {100}


def test_cross_book_without_books_fails_before_any_work(project, tmp_path, monkeypatch):
    (tmp_path / "empty" / "ames").mkdir(parents=True)
    monkeypatch.setitem(classification.CORPORA, "en", Corpus("en", "english", tmp_path / "empty", frozenset({"ames"})))
    with pytest.raises(RuntimeError, match="at least one .txt per author"):
        experiment.run(options(), [SPEC], {"en": None}, {})


def test_another_extractor_has_its_own_results(project):
    experiment.run(options(extractor="neural"), [SPEC], {"en": None}, {})
    baselines.run(options(extractor="neural", methods=["logreg"]), [SPEC], {"en": None}, {})
    assert record(project / "neural")["method"] == "random_forest"
    assert record(project / "neural" / "baselines" / "logreg")["method"] == "logreg"
    assert not (project / "all_results.csv").exists() and not list(project.rglob("*.png"))


@pytest.fixture
def explained(project, neural, monkeypatch):
    """``authorship explain`` on the tiny corpus; the folder it writes to."""
    monkeypatch.setattr(explain, "LANG", "en")
    monkeypatch.setattr(explain, "_specs", lambda: (SPEC, {"neural": neural}))
    monkeypatch.setattr(explain, "corpus_state", lambda: {"corpus_version": "v-test"})
    monkeypatch.setattr(paths, "EXPLAIN_DIR", project / "explain")
    return project / "explain"


def test_explained_decisions_are_those_of_the_method(project, explained):
    baselines.run(options(mode="cross_book", methods=["readable", "readable_gated"]), [SPEC], {"en": None}, {})
    assert explain.run(options(), {}) == 0
    decisions = pd.read_csv(explained / "decisions.csv")
    for method, column in (("readable_gated", "first"), ("readable", "readable")):
        saved = pd.read_csv(project / "baselines" / method / "predictions_cross_book.csv")
        assert decisions["text_sha256"].tolist() == saved["text_sha256"].tolist()
        assert decisions[column].tolist() == saved["predicted"].tolist()
    assert np.allclose(decisions[["ngrams", "stylometrix", "neural"]].sum(axis=1), decisions["lead"])
    assert (decisions.loc[~decisions["corrected"], "neural"] == 0).all()
    summary = pd.read_csv(explained / "summary.csv")
    assert summary["lengths"].tolist() == ["100-100", "100-450"] and not summary["n"].diff()[1]
    assert summary.filter(like="ngrams_").sum(axis=1).tolist() == pytest.approx([1, 1])
    assert set(pd.read_csv(explained / "calibration.csv")["method"]) == set(explain.CALIBRATED)
    assert pd.read_csv(explained / "stability.csv")["same_author"].between(0, 1).all()


class WordEncoder:
    """One token per word; its two hidden states count the marker words and the others."""

    def tokenize(self, text):
        return [int(w.strip("“”.!?").lower() in MARKERS) for w in text.split()]

    def hidden_states(self, tokens):
        return np.array([[t, 1 - t] for t in tokens], dtype=float)


def test_removal_decides_again_without_the_named_words(explained, monkeypatch):
    def vectors(name, texts, args):
        if name == "neural":
            return np.array([WordEncoder().hidden_states(WordEncoder().tokenize(t)).mean(axis=0) for t in texts])
        return np.array([[t.lower().split().count(m) / len(t.split()) for m in MARKERS] for t in texts])

    monkeypatch.setattr(explain, "_vectors", vectors)
    monkeypatch.setattr(explain, "_encoder_pool", lambda args: ThreadPoolExecutor(1))
    monkeypatch.setattr(explain.neural, "worker_encoder", WordEncoder())
    assert explain.removal(options(model_lengths=[100]), {}) == 0
    table = pd.read_csv(explained / "removal.csv")
    n = table.groupby("evidence").size()
    assert set(n.index) == {"n-grams", "whole decision", "neural model"} and n.nunique() == 1
    ngrams = table[table["evidence"] == "n-grams"]
    assert (ngrams["fall_named"] > ngrams["fall_random"]).mean() > 0.95
    summary = pd.read_csv(explained / "removal_summary.csv").set_index("evidence")
    assert summary.loc["n-grams", "difference_lo"] > 0 and summary.loc["whole decision", "changed_random"] >= 0
