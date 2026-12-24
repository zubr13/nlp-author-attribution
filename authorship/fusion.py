"""Late fusion: one model per input block, their class probabilities combined.

A block is one view of a chunk (the StyloMetrix vector, the chunk text, later
a neural embedding) with its own model; :class:`LateFusion` fits every block
model and combines their ``predict_proba`` with a swappable strategy
(:data:`STRATEGIES`):

- ``mean``: the average of the blocks' probabilities;
- ``weighted``: a weighted average, the weights (a grid on the simplex, step
  0.1) chosen by the log loss of out-of-fold probabilities;
- ``stacking``: multinomial logistic regression on the out-of-fold
  probabilities of all blocks.

Out-of-fold probabilities come from an inner split of the training chunks
only. It mirrors the outer split: when :class:`Blocks` carries the book of
each row (cross_book), each inner fold holds out whole books of every author;
otherwise (within_book) the folds are stratified by author. Test chunks are
only ever predicted.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from authorship.seed import RANDOM_SEED

log = logging.getLogger(__name__)

INNER_FOLDS = 3
WEIGHT_STEP = 0.1
# (name, input, make): ``input`` is a key of Blocks.inputs, ``make`` builds an
# unfitted model with predict_proba.
Block = tuple[str, str, Callable[[], Any]]


@dataclass(frozen=True)
class Blocks:
    """Row-aligned inputs of a fusion model: one array per input name, and the
    book of each row for the inner split (``None``: folds by author only)."""

    inputs: dict[str, np.ndarray]
    groups: np.ndarray | None = None

    def __len__(self) -> int:
        return len(next(iter(self.inputs.values())))

    def __getitem__(self, rows) -> Blocks:
        groups = None if self.groups is None else self.groups[rows]
        return Blocks({k: v[rows] for k, v in self.inputs.items()}, groups)


class Strategy:
    """Turns the class probabilities of every block into one."""

    needs_oof: ClassVar[bool] = False

    def fit(self, probas: list[np.ndarray], y: np.ndarray, classes: np.ndarray) -> Strategy:
        return self

    def combine(self, probas: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError


class Mean(Strategy):
    def combine(self, probas):
        return np.mean(probas, axis=0)


class Weighted(Strategy):
    needs_oof = True

    def fit(self, probas, y, classes):
        grid = _simplex(len(probas), WEIGHT_STEP)
        losses = [log_loss(y, _clip(np.tensordot(w, probas, axes=1)), labels=classes) for w in grid]
        self.weights_ = grid[int(np.argmin(losses))]
        log.info("    fusion weights %s", np.round(self.weights_, 2).tolist())
        return self

    def combine(self, probas):
        return np.tensordot(self.weights_, probas, axes=1)


class Stacking(Strategy):
    needs_oof = True

    def fit(self, probas, y, classes):
        self.meta_ = LogisticRegression(C=1.0, max_iter=5000).fit(np.hstack(probas), y)
        return self

    def combine(self, probas):
        return self.meta_.predict_proba(np.hstack(probas))


STRATEGIES: dict[str, type[Strategy]] = {"mean": Mean, "weighted": Weighted, "stacking": Stacking}


def _simplex(n: int, step: float) -> np.ndarray:
    """Weight vectors of ``n`` blocks on a grid of ``step``, the most even first (ties go to it)."""
    k = round(1 / step)
    grid = np.array([c for c in itertools.product(range(k + 1), repeat=n) if sum(c) == k], dtype=float) / k
    return grid[np.argsort(np.abs(grid - 1 / n).sum(axis=1), kind="stable")]


def _book_folds(books: dict[str, list[str]], groups: np.ndarray, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """``k`` folds; each author's books, shuffled, go to the folds in turn."""
    rng = np.random.default_rng(RANDOM_SEED)
    fold_of = {b: i % k for author_books in books.values() for i, b in enumerate(rng.permutation(author_books))}
    fold = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(k)]


def _clip(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


class LateFusion(ClassifierMixin, BaseEstimator):
    """One model per block, probabilities combined by ``strategy`` (see the module docstring)."""

    def __init__(self, blocks: Sequence[Block], strategy: str = "mean", inner_folds: int = INNER_FOLDS):
        self.blocks = blocks
        self.strategy = strategy
        self.inner_folds = inner_folds

    def _proba(self, model, x) -> np.ndarray:
        """``model``'s probabilities in the columns of ``classes_`` (0 for authors it never saw)."""
        out = np.zeros((len(x), len(self.classes_)))
        out[:, np.searchsorted(self.classes_, model.classes_)] = model.predict_proba(x)
        return out

    def _fit_blocks(self, X: Blocks, y: np.ndarray) -> list:
        return [make().fit(X.inputs[name], y) for _, name, make in self.blocks]

    def _inner_folds(self, X: Blocks, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """(train, test) row indices; with books, each fold tests whole books of every author."""
        if X.groups is not None:
            books = {a: sorted(set(X.groups[y == a])) for a in self.classes_}
            k = min(self.inner_folds, min(len(b) for b in books.values()))
            if k >= 2:
                return _book_folds(books, X.groups, k)
            log.warning("an author has one training book: fusion's inner folds split chunks, not books")
        k = min(self.inner_folds, int(np.unique(y, return_counts=True)[1].min()))
        if k < 2:
            raise ValueError(f"the {self.strategy} strategy needs at least 2 chunks per author for its inner folds")
        return list(StratifiedKFold(k, shuffle=True, random_state=RANDOM_SEED).split(np.zeros(len(y)), y))

    def _oof(self, X: Blocks, y: np.ndarray) -> list[np.ndarray]:
        """Out-of-fold probabilities of every block on the training rows."""
        oof = [np.zeros((len(y), len(self.classes_))) for _ in self.blocks]
        for inner_train, inner_test in self._inner_folds(X, y):
            models = self._fit_blocks(X[inner_train], y[inner_train])
            for i, (model, (_, name, _)) in enumerate(zip(models, self.blocks, strict=True)):
                oof[i][inner_test] = self._proba(model, X.inputs[name][inner_test])
        return oof

    def fit(self, X: Blocks, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.strategy_ = STRATEGIES[self.strategy]()
        if self.strategy_.needs_oof:
            self.strategy_.fit(self._oof(X, y), y, self.classes_)
        self.models_ = self._fit_blocks(X, y)
        return self

    def block_proba(self, i: int, x: np.ndarray) -> np.ndarray:
        """Probabilities of block ``i``'s model for its input ``x``, in the columns of ``classes_``."""
        return self._proba(self.models_[i], x)

    def predict_proba(self, X: Blocks) -> np.ndarray:
        return self.strategy_.combine([self.block_proba(i, X.inputs[key]) for i, (_, key, _) in enumerate(self.blocks)])

    def predict(self, X: Blocks) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
