"""The additive fusion, and the exact split of its decisions."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from authorship import explanation
from authorship.additive import THRESHOLDS, AdditiveFusion, fit_scales, fit_threshold, linear_terms
from authorship.explanation import KINDS, NgramEvidence, explain, ngram_evidence, pair_weights
from authorship.fusion import Blocks
from authorship.models import METHODS, READABLE_BLOCKS, READABLES, _char_svm, model_settings
from authorship.preprocessing.wordkinds import word_kinds
from authorship.stats import calibration, clustered_mean

AUTHORS = np.array(["a", "b", "c"])
WORDS = {"a": "батькові синові братові", "b": "батьку сину брату", "c": "хата поле річка"}


def data(n_books=4, per_book=8, seed=0, authors=AUTHORS):
    """Texts whose endings, a noisy style vector and an informative embedding tell the authors apart."""
    rng = np.random.default_rng(seed)
    y = np.repeat(authors, n_books * per_book)
    books = np.array([f"{a}{i // per_book}" for a in authors for i in range(n_books * per_book)])
    common = "і не в на що він та до за але".split()
    texts = np.array(
        [" ".join(rng.permutation([*rng.choice(common, 12), *rng.choice(WORDS[a].split(), 3)])) + "." for a in y],
        dtype=object,
    )
    style = (y[:, None] == authors).astype(float) + rng.normal(0, 1.5, (len(y), len(authors)))
    neural = (y[:, None] == authors).astype(float) + rng.normal(0, 0.3, (len(y), len(authors)))
    return Blocks({"text": texts, "features": style, "neural": neural}, books), y


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


BASE = (("words", "text", _char_svm), ("style", "features", logreg))
NEURAL = ("neural", "neural", logreg)


@pytest.fixture(scope="module", params=["base", "corrected", "gated"])
def fitted(request):
    X, y = data()
    test = np.isin(X.groups, ["a3", "b3", "c3"])
    model = AdditiveFusion(BASE, None if request.param == "base" else NEURAL, request.param == "gated")
    return model.fit(X[~test], y[~test]), X[test], y[test]


def test_it_predicts_unseen_books(fitted):
    model, X, y = fitted
    proba = model.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.mean(model.predict(X) == y) > 0.8


def test_the_parts_add_up_to_the_log_odds(fitted):
    model, X, _ = fitted
    proba = np.log(model.predict_proba(X))
    for row, d in enumerate(explain(model, X)):
        first, second = np.searchsorted(model.classes_, [d.first, d.second])
        assert d.lead == pytest.approx(proba[row, first] - proba[row, second])
        assert d.lead >= 0 and d.first == model.predict(X[[row]])[0]


def test_the_ngram_shares_add_up_to_the_block(fitted):
    model, X, _ = fitted
    terms = model.terms(X)
    for row, d in enumerate(explain(model, X, terms)):
        weights = pair_weights(model, terms[0], d, "words")
        found = ngram_evidence(model.models_[0][0], X.inputs["text"][row], terms[0].values[row], weights)
        first, second = np.searchsorted(model.classes_, [d.first, d.second])
        constant = d.scales["words"] * (terms[0].intercept[first] - terms[0].intercept[second])
        assert found.share.sum() + constant == pytest.approx(d.parts["words"])
        assert sum(found.by_kind().values()) == pytest.approx(found.share.sum())
        assert found.by_ngram()["share"].sum() == pytest.approx(found.share.sum())
        assert explanation.fold_overlaps(found.by_ngram(), found.text)["share"].sum() == pytest.approx(found.share.sum())
        assert found.by_character().sum() == pytest.approx(found.share.sum())


def test_the_base_does_not_depend_on_the_correction():
    X, y = data()
    alone, corrected = AdditiveFusion(BASE).fit(X, y), AdditiveFusion(BASE, NEURAL, gated=True).fit(X, y)
    assert alone.scales_.tolist() == corrected.scales_.tolist()
    ratio = corrected.correction_scales_[:2] / corrected.scales_
    assert ratio[0] == pytest.approx(ratio[1])  # the proportions inside the base stay
    assert [d.first for d in explain(alone, X)] == [d.readable for d in explain(corrected, X)]


def test_two_authors_get_symmetric_scores():
    X, y = data(authors=AUTHORS[:2])
    model = logreg().fit(X.inputs["neural"], y)
    scores = linear_terms(model, X.inputs["neural"]).scores()
    assert np.allclose(scores[:, 1] - scores[:, 0], model.decision_function(X.inputs["neural"]))
    assert (AdditiveFusion(BASE, NEURAL).fit(X, y).predict(X) == y).mean() > 0.9


def test_scales_are_never_negative_and_stay_finite():
    y = np.repeat(AUTHORS, 10)
    perfect = (y[:, None] == AUTHORS).astype(float)
    scales = fit_scales([perfect, -perfect], y, AUTHORS)
    assert scales[1] == 0 and 0 < scales[0] < 100


def test_the_threshold_is_the_lowest_that_loses_nothing():
    truth = np.array([0, 0, 1, 1])
    base = np.array([[0.9, 0.1], [0.45, 0.55], [0.1, 0.9], [0.2, 0.8]])  # wrong once, and unsure there
    right = np.eye(2)[truth]
    assert fit_threshold(base, right, truth) == 0.6
    assert fit_threshold(base, base, truth) == THRESHOLDS[0]
    assert fit_threshold(1 - right, right, truth) == THRESHOLDS[-1]


def test_kinds_come_from_the_place_in_the_word():
    text = "Мати дала Чіпці хліба, а він не взяв."
    kinds = {text[a:b]: k for a, b, k in word_kinds(text)}
    assert kinds == {"Мати": "content", "дала": "content", "Чіпці": "name", "хліба": "content", "а": "function",
                     "він": "function", "не": "function", "взяв": "content"}
    grams = ["а, ", "а в", "іпц", "він", "ба", "хлі", "зяв"]
    start = np.array([text.index(g) for g in grams])
    found = explanation._kinds(text, start, np.array([len(g) for g in grams]))
    assert [KINDS[k] for k in found] == ["punctuation", "across", "name", "function", "ending", "stem", "ending"]


@pytest.mark.parametrize("text, kind", [
    ("Прийшов Іван.", "name"), ("— Іван прийшов.", "name"), ("Хата стояла.", "content"),
    ("То була Хата.", "name"), ("Вона пішла.", "function"), ("Уже пішла.", "function"),
])
def test_capitals_at_the_start_of_a_sentence_are_not_names(text, kind):
    words = {text[a:b]: k for a, b, k in word_kinds(text)}
    assert words[next(w for w in ("Іван", "Хата", "Вона", "Уже") if w in words)] == kind


def test_overlapping_ngrams_are_one_row():
    rows = [("ending", "ові ", 2, 0.5), ("name", "Макс", 3, 0.4), ("ending", "ві", 5, 0.2), ("name", "акси", 3, 0.2),
            ("name", "ксим", 3, 0.1), ("stem", "ові", 1, 0.09), ("name", "сим", 3, -0.08), ("stem", "вій", 1, 0.07)]
    table = pd.DataFrame(rows, columns=["kind", "ngram", "count", "share"])
    folded = explanation.fold_overlaps(table, "Максим Максиму Максимові синові свій")
    assert sorted(folded[["kind", "ngram", "count"]].to_numpy().tolist()) == [
        ["ending", "ові ", 2], ["name", "Максим", 3], ["name", "сим", 3], ["stem", "вій", 1], ["stem", "ові", 1]]
    assert folded["share"].sum() == pytest.approx(table["share"].sum())  # "овій" is not in the text


def test_named_and_random_words():
    text = "раз два три чотири"
    share = np.array([1.0, -1.0, 0.5])
    evidence = NgramEvidence(text, np.array([4, 0, 12]), np.array([3, 3, 3]), share, np.zeros(3, dtype=int))
    words, word_of = explanation.split_words(text)
    assert words == text.split() and len(word_of) == len(text)
    named = explanation.named_words(evidence, 0.5)
    assert named.tolist() == [1, 3] and explanation.without(words, named) == "раз три"
    drawn = explanation.random_words(words, named, np.random.default_rng(0))
    assert sorted(len(words[i]) for i in drawn) == [3, 6]


def test_token_shares_add_up_to_the_neural_part():
    rng = np.random.default_rng(0)
    y = np.repeat(AUTHORS, 10)
    X = (y[:, None] == AUTHORS) + rng.normal(0, 0.5, (30, 3))
    model = logreg().fit(X, y)
    states = rng.normal(0, 1, (7, 3))
    weights = model[-1].coef_[0] - model[-1].coef_[1]
    shares = explanation.token_evidence(states, model[0], weights)
    scores = linear_terms(model, states.mean(axis=0, keepdims=True)).scores()[0]
    assert shares.sum() + model[-1].intercept_[0] - model[-1].intercept_[1] == pytest.approx(scores[0] - scores[1])


def test_the_registry_names_the_roles_of_the_blocks():
    assert READABLES == ("readable", "readable_neural", "readable_gated")
    settings = model_settings(METHODS["readable_gated"].make())
    assert [(b["name"], b["role"]) for b in settings["blocks"]] == [
        ("char_svm", "base"), ("logreg", "base"), ("neural_logreg", "correction")]
    assert settings["gated"] and not model_settings(METHODS["readable_neural"].make())["gated"]
    assert METHODS["readable"].make().blocks == READABLE_BLOCKS and not METHODS["readable"].extractors
    assert "<function" not in json.dumps(settings, default=str)


def test_calibration_of_a_model_that_is_too_sure():
    rows = pd.DataFrame({"method": "m", "top": [0.95] * 10, "right": [True] * 5 + [False] * 5,
                         "truth": [0.95] * 5 + [0.05] * 5, "squared": 0.0})
    assert calibration(rows).loc[0, "ece"] == pytest.approx(0.45)


def test_clustered_mean_is_wider_than_its_point():
    values = pd.Series([1.0, 1.0, 3.0, 3.0])
    mean, low, high = clustered_mean(values, pd.Series(["x", "x", "y", "y"]), pd.Series(["a"] * 4), ("t",))
    assert (mean, low, high) == (2.0, 1.0, 3.0)
