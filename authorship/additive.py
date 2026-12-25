"""A fusion whose decision is a sum: every feature of every block has an exact share in it.

:class:`~authorship.fusion.LateFusion` averages probabilities, and an average
of probabilities cannot be split into the features behind it. Here every block
is a linear model, and its class scores (not probabilities) are multiplied by
one number per block and added up. The difference between the scores of two
authors is then the logarithm of the odds between them, and a plain sum over
n-grams, StyloMetrix features and embedding dimensions
(:mod:`authorship.explanation` reads it).

The blocks have two roles:

- the ``base`` can be read by a person: character n-grams and StyloMetrix. Its
  multipliers are fitted without the neural model.
- the ``correction``, the neural model, is added to the finished base. The
  proportions inside the base stay as they are.

With ``gated`` the correction is used only where the base is unsure: where the
probability of its first author is below a threshold. The threshold is the
lowest one that loses no accuracy on the training chunks against correcting
every chunk, so as many decisions as possible rest on the base alone.

Multipliers and threshold come from out-of-fold scores of the training chunks,
with the inner folds of :mod:`authorship.fusion`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin

from authorship.fusion import INNER_FOLDS, Block, Blocks, inner_folds

log = logging.getLogger(__name__)

# 0 never corrects; above 1 always does.
THRESHOLDS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01)


@dataclass(frozen=True)
class Terms:
    """A linear block on some rows: ``values @ weights.T + intercept`` are its class scores."""

    values: Any  # an array or a sparse matrix, rows × features, as the linear model sees them
    weights: np.ndarray  # classes × features
    intercept: np.ndarray  # classes

    def scores(self) -> np.ndarray:
        return np.asarray(self.values @ self.weights.T) + self.intercept


def linear_terms(model, x) -> Terms:
    """The terms of a fitted pipeline that ends in a linear classifier, for its input ``x``."""
    linear = model[-1]
    weights, intercept = linear.coef_, linear.intercept_
    if len(linear.classes_) == 2:  # one row for the second class: half of it for one, half against the other
        weights, intercept = np.vstack([-weights, weights]) / 2, np.hstack([-intercept, intercept]) / 2
    return Terms(model[:-1].transform(x), weights, intercept)


def fit_scales(scores: Sequence[np.ndarray], y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """One multiplier of at least 0 per score matrix, for the lowest log loss of their sum.

    A penalty like that of logistic regression with C = 1, on scores brought
    to the same spread, keeps them finite when the scores separate the
    authors without an error.
    """
    spread = np.array([s.std() or 1.0 for s in scores])
    stacked = np.stack([s / d for s, d in zip(scores, spread, strict=True)])
    truth = np.searchsorted(classes, y)
    rows = np.arange(len(y))

    def loss(scale: np.ndarray) -> tuple[float, np.ndarray]:
        total = np.tensordot(scale, stacked, axes=1)
        error = softmax(total, axis=1)
        value = -log_softmax(total, axis=1)[rows, truth].sum() + scale @ scale / 2
        error[rows, truth] -= 1
        return float(value), np.tensordot(stacked, error, axes=2) + scale

    fitted = minimize(loss, np.ones(len(scores)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(scores))
    return fitted.x / spread


def fit_threshold(base: np.ndarray, corrected: np.ndarray, truth: np.ndarray) -> float:
    """The lowest threshold whose decisions are as often right as those of ``corrected``."""
    goal = np.mean(corrected.argmax(axis=1) == truth)
    for threshold in THRESHOLDS:
        chosen = np.where(base.max(axis=1) < threshold, corrected.argmax(axis=1), base.argmax(axis=1))
        if np.mean(chosen == truth) >= goal:
            return threshold
    return THRESHOLDS[-1]


class AdditiveFusion(ClassifierMixin, BaseEstimator):
    """Linear blocks whose scaled scores are added up (see the module docstring)."""

    def __init__(
        self, base: Sequence[Block], correction: Block | None = None, gated: bool = False, folds: int = INNER_FOLDS
    ):
        self.base = base
        self.correction = correction
        self.gated = gated
        self.folds = folds

    @property
    def blocks(self) -> tuple[Block, ...]:
        """The base, then the correction if there is one."""
        return (*self.base, *([] if self.correction is None else [self.correction]))

    def _oof(self, X: Blocks, y: np.ndarray) -> list[np.ndarray]:
        """Out-of-fold scores of every block on the training rows."""
        out = [np.zeros((len(y), len(self.classes_))) for _ in self.blocks]
        for train, test in inner_folds(X, y, self.folds):
            for scores, (_, name, make) in zip(out, self.blocks, strict=True):
                model = make().fit(X.inputs[name][train], y[train])
                scores[test] = linear_terms(model, X.inputs[name][test]).scores()
        return out

    def fit(self, X: Blocks, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        scores = self._oof(X, y)
        n = len(self.base)
        self.scales_ = fit_scales(scores[:n], y, self.classes_)
        self.threshold_ = 0.0
        if self.correction is not None:
            base = np.tensordot(self.scales_, scores[:n], axes=1)
            whole, extra = fit_scales([base, scores[n]], y, self.classes_)
            corrected = whole * base + extra * scores[n]
            self.correction_scales_ = np.array([*(whole * self.scales_), extra])
            self.threshold_ = THRESHOLDS[-1]
            if self.gated:
                truth = np.searchsorted(self.classes_, y)
                self.threshold_ = fit_threshold(softmax(base, axis=1), softmax(corrected, axis=1), truth)
            log.info("    base %s, corrected %s, below %.2f", np.round(self.scales_, 2).tolist(),
                     np.round(self.correction_scales_, 2).tolist(), self.threshold_)
        self.models_ = [make().fit(X.inputs[name], y) for _, name, make in self.blocks]
        return self

    def terms(self, X: Blocks) -> list[Terms]:
        """The unscaled linear terms of every block."""
        return [linear_terms(m, X.inputs[name]) for m, (_, name, _) in zip(self.models_, self.blocks, strict=True)]

    def scales(self, scores: Sequence[np.ndarray]) -> np.ndarray:
        """Rows × blocks: what every block's scores are multiplied by; 0 for a correction that is not used."""
        base = np.tensordot(self.scales_, scores[: len(self.base)], axes=1)
        out = np.zeros((len(base), len(self.blocks)))
        out[:, : len(self.base)] = self.scales_
        if self.correction is not None:
            out[softmax(base, axis=1).max(axis=1) < self.threshold_] = self.correction_scales_
        return out

    def predict_proba(self, X: Blocks) -> np.ndarray:
        scores = [t.scores() for t in self.terms(X)]
        return softmax(np.einsum("rb,brc->rc", self.scales(scores), np.stack(scores)), axis=1)

    def predict(self, X: Blocks) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
