"""Scores and per-chunk predictions of a model on a saved split."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from authorship.fusion import Blocks
from authorship.models import random_forest
from authorship.splits import split_masks

log = logging.getLogger(__name__)


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("author", "book", "text")]


def feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Feature matrix, labels and a mask of rows without NaN features."""
    feature_cols = _feature_columns(df)
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = df["author"].to_numpy()
    valid = ~np.isnan(X).any(axis=1)
    if not valid.all():
        log.warning("dropping %d rows with NaN features", int((~valid).sum()))
    X = np.where(np.isfinite(X), X, 0.0)
    return X, y, valid


def nan_report(df: pd.DataFrame) -> dict:
    """Rows that ``feature_matrix`` drops for NaN features, by feature and author."""
    values = df[_feature_columns(df)].apply(pd.to_numeric, errors="coerce")
    nan = values.isna()
    dropped = nan.any(axis=1).to_numpy()
    per_feature = nan.sum()
    return {
        "n_samples": len(df),
        "n_nan_dropped": int(dropped.sum()),
        "nan_features": {k: int(v) for k, v in per_feature[per_feature > 0].items()},
        "nan_dropped_by_author": {
            k: int(v) for k, v in df.loc[dropped, "author"].value_counts().sort_index().items()
        },
    }


def model_inputs(
    kind: str, df: pd.DataFrame, texts: np.ndarray, extra: dict[str, np.ndarray] | None = None
) -> np.ndarray | Blocks | None:
    """The ``inputs`` of :func:`evaluate` for a method's input ``kind`` (``Method.input``).

    ``blocks`` carries the book of each row, so fusion's inner folds keep
    books whole; within_book's outer folds don't, and its inner folds then
    don't either (``evaluate`` drops the groups). ``extra`` adds inputs,
    row-aligned with ``df``: the vectors of other extractors, by name.
    """
    if kind == "features":
        return None
    if kind == "text":
        return texts
    X, _, _ = feature_matrix(df)
    return Blocks({"features": X, "text": texts} | (extra or {}), df["book"].to_numpy())


def evaluate(
    df: pd.DataFrame,
    split: dict,
    make_model: Callable[[], Any] = random_forest,
    inputs: np.ndarray | Blocks | None = None,
) -> tuple[list[dict], list[dict]]:
    """Scores per fold or round of a saved split, and the prediction for every test chunk.

    Scores: ``fold, round, accuracy, macro_f1, n_test, n_excluded``. Macro-F1
    averages the F1 of the authors present in that test set, each with equal
    weight. Predictions: ``fold, round, text_sha256, book, author, predicted``.

    ``make_model`` builds the classifier (default: the Random Forest);
    ``inputs``, row-aligned with ``df``, replaces the feature matrix as its
    input (the chunk texts, or :class:`Blocks`; see :func:`model_inputs`).
    Rows with NaN features are left out either way, so every model is tested
    on the same chunks.
    """
    from sklearn.metrics import f1_score

    features, y, valid = feature_matrix(df)
    within = split["mode"] == "within_book"
    if isinstance(inputs, Blocks) and within:
        inputs = Blocks(inputs.inputs)
    X = features if inputs is None else inputs
    unit = "fold" if within else "round"
    hashes = np.array([c["text_sha256"] for c in split["chunks"]])
    books = df["book"].to_numpy()
    masks = split_masks(split, valid)
    clf = make_model()
    scores: list[dict] = []
    predictions: list[dict] = []
    for idx, train, test, n_excluded in masks:
        if not test.any():
            log.warning("%s %d: no test rows; skip", unit, idx)
            continue
        if len(set(y[train])) < 2:
            log.warning("%s %d: training has <2 classes; skip", unit, idx)
            continue
        clf.fit(X[train], y[train])
        pred = clf.predict(X[test])
        acc = float(np.mean(pred == y[test]))
        f1 = float(
            f1_score(y[test], pred, labels=np.unique(y[test]), average="macro", zero_division=0)
        )
        key = {"fold": idx, "round": None} if within else {"fold": None, "round": idx}
        scores.append(
            key | {"accuracy": acc, "macro_f1": f1, "n_test": int(test.sum()), "n_excluded": n_excluded}
        )
        predictions += [
            key | {"text_sha256": h, "book": b, "author": a, "predicted": p}
            for h, b, a, p in zip(hashes[test], books[test], y[test], pred, strict=True)
        ]
        log.info(
            "  %s %d/%d  n_test=%d  excluded=%d  acc=%.4f  macro-F1=%.4f",
            unit, idx + 1, len(masks), int(test.sum()), n_excluded, acc, f1,
        )
    return scores, predictions
