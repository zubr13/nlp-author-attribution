"""Late fusion: blocks, strategies, inner folds and the run-record settings."""

import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from authorship.fusion import STRATEGIES, Blocks, LateFusion, _simplex
from authorship.models import FUSION_BLOCKS, HYBRID_BLOCKS, HYBRIDS, METHODS, PlattSVM, model_settings

AUTHORS = np.array(["a", "b", "c"])


def data(n_books=4, per_book=10, seed=0):
    """Block ``good`` separates the authors, block ``noise`` is random; 3 authors × ``n_books`` books."""
    rng = np.random.default_rng(seed)
    y = np.repeat(AUTHORS, n_books * per_book)
    books = np.array([f"{a}{i // per_book}" for a in AUTHORS for i in range(n_books * per_book)])
    good = (y[:, None] == AUTHORS).astype(float) + rng.normal(0, 0.3, (len(y), 3))
    noise = rng.normal(0, 1, (len(y), 3))
    return Blocks({"good": good, "noise": noise}, books), y


def logreg():
    return LogisticRegression(max_iter=1000)


BLOCKS = (("good", "good", logreg), ("noise", "noise", logreg))


def test_blocks_index_every_input_and_the_books():
    X, _ = data()
    part = X[np.arange(len(X)) < 5]
    assert len(part) == 5 and part.groups.tolist() == ["a0"] * 5
    assert {k: v.shape[0] for k, v in part.inputs.items()} == {"good": 5, "noise": 5}
    assert Blocks(X.inputs)[[0, 1]].groups is None


def test_simplex_grid_sums_to_one_and_starts_even():
    grid = _simplex(2, 0.1)
    assert len(grid) == 11 and np.allclose(grid.sum(axis=1), 1.0)
    assert grid[0].tolist() == [0.5, 0.5]
    assert len(_simplex(3, 0.1)) == 66


@pytest.mark.parametrize("groups", [True, False])
def test_inner_folds_keep_books_whole(groups):
    X, y = data()
    X = X if groups else Blocks(X.inputs)
    model = LateFusion(BLOCKS, "stacking")
    model.classes_ = AUTHORS
    folds = list(model._inner_folds(X, y))
    assert len(folds) == 3
    for train, test in folds:
        assert set(y[test]) == set(y[train]) == set(AUTHORS)
        if X.groups is not None:
            assert not set(X.groups[train]) & set(X.groups[test])


def test_one_book_per_author_falls_back_to_chunk_folds(caplog):
    X, y = data(n_books=1)
    LateFusion(BLOCKS, "weighted").fit(X, y)
    assert "one training book" in caplog.text
    with pytest.raises(ValueError, match="2 chunks"):
        LateFusion(BLOCKS, "stacking").fit(X[[0, 10, 20]], y[[0, 10, 20]])


def test_weighted_strategy_trusts_the_informative_block():
    X, y = data()
    model = LateFusion(BLOCKS, "weighted").fit(X, y)
    assert model.strategy_.weights_[0] >= 0.8


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_every_strategy_predicts_unseen_books(strategy):
    X, y = data()
    test = np.isin(X.groups, ["a3", "b3", "c3"])
    model = LateFusion(BLOCKS, strategy).fit(X[~test], y[~test])
    proba = model.predict_proba(X[test])
    assert proba.shape == (test.sum(), 3) and np.allclose(proba.sum(axis=1), 1.0)
    assert np.mean(model.predict(X[test]) == y[test]) > 0.8


def test_probabilities_of_an_author_a_block_never_saw_are_zero():
    X, y = data()
    model = LateFusion(BLOCKS)
    model.classes_ = AUTHORS
    two = logreg().fit(X.inputs["good"][y != "b"], y[y != "b"])
    proba = model._proba(two, X.inputs["good"][:4])
    assert (proba[:, 1] == 0).all() and np.allclose(proba.sum(axis=1), 1.0)


def test_fusion_methods_use_the_char_svm_and_stylometrix_blocks():
    assert [(name, key) for name, key, _ in FUSION_BLOCKS] == [("char_svm", "text"), ("logreg", "features")]
    settings = model_settings(METHODS["fusion_weighted"].make())
    assert settings["strategy"] == "weighted" and [b["name"] for b in settings["blocks"]] == ["char_svm", "logreg"]
    calibrated = settings["blocks"][0]["steps"][1]
    assert calibrated["class"] == "PlattSVM" and calibrated["estimator"]["class"] == "LinearSVC"
    assert "<function" not in json.dumps(settings, default=str)


def test_hybrids_add_the_neural_block():
    assert HYBRID_BLOCKS == (*FUSION_BLOCKS, HYBRID_BLOCKS[2]) and HYBRID_BLOCKS[2][:2] == ("neural_logreg", "neural")
    read = {m: [key for _, key, _ in METHODS[m].make().blocks] for m in HYBRIDS}
    assert read["hybrid_mean"] == read["hybrid_weighted"] == read["hybrid_stacking"] == ["text", "features", "neural"]
    assert read["hybrid_char_neural"] == ["text", "neural"] and read["hybrid_style_neural"] == ["features", "neural"]


@pytest.mark.parametrize("per_author", [1, 2, 5])
def test_platt_svm_calibrates_with_few_chunks_per_author(per_author, caplog):
    rng = np.random.default_rng(0)
    y = np.repeat(AUTHORS, per_author)
    X = (y[:, None] == AUTHORS).astype(float) + rng.normal(0, 0.1, (len(y), 3))
    model = PlattSVM().fit(X, y)
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1.0)
    assert (model.predict(X) == y).all()
    assert ("one training chunk" in caplog.text) == (per_author == 1)
