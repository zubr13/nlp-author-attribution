"""Which feature groups drive accuracy, on the test sets of a saved split.

For every fold or round, with the Random Forest:

- Group permutation importance: accuracy drop on the test set when all
  features of one group are shuffled together across test rows
  (``N_PERMUTATIONS`` times). Shuffling the group as a whole avoids the
  near-zero single-feature scores caused by correlated features.
- Group ablation: accuracy of a model trained on that group only, and on all
  features except that group.
- Add-features curve: features ranked by the full model's impurity importance
  (computed on the training rows only), then a model on the top-k features
  for growing k.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from authorship.evaluation import feature_matrix
from authorship.extractors.base import ExtractorSpec
from authorship.models import random_forest
from authorship.seed import RANDOM_SEED
from authorship.splits import split_masks

N_PERMUTATIONS = 10
CURVE_KS = (1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150)

log = logging.getLogger(__name__)


def _fit_score(X: np.ndarray, y: np.ndarray, train, test, cols) -> float:
    clf = random_forest().fit(X[train][:, cols], y[train])
    return float(clf.score(X[test][:, cols], y[test]))


def analyse(
    df: pd.DataFrame, split: dict, spec: ExtractorSpec, length: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """Group, feature and add-features curve rows for the chunks ``df`` (all features of ``spec``)."""
    lang, mode = spec.lang, split["mode"]
    X, y, valid = feature_matrix(df)

    codes = spec.feature_codes
    group_of = {f["code"]: f["category"] for f in spec.schema}
    groups = list(dict.fromkeys(group_of[c] for c in codes))
    group_cols = {g: np.array([i for i, c in enumerate(codes) if group_of[c] == g]) for g in groups}
    all_cols = np.arange(len(codes))
    ks = [k for k in CURVE_KS if k < len(codes)] + [len(codes)]
    split_col = "fold" if mode == "within_book" else "round"

    group_rows: list[dict] = []
    feature_rows: list[dict] = []
    curve_rows: list[dict] = []
    for idx, train, test, _ in split_masks(split, valid):
        if not test.any() or len(set(y[train])) < 2:
            continue
        base = {"language": lang, "mode": mode, "length": length, split_col: idx}
        full = random_forest().fit(X[train], y[train])
        X_test, y_test = X[test], y[test]
        full_acc = float(full.score(X_test, y_test))

        order = np.argsort(-full.feature_importances_, kind="stable")
        for rank, i in enumerate(order, start=1):
            feature_rows.append(
                base
                | {
                    "feature": codes[i],
                    "group": group_of[codes[i]],
                    "impurity_importance": float(full.feature_importances_[i]),
                    "rank": rank,
                }
            )

        rng = np.random.default_rng([RANDOM_SEED, length, idx])
        for g in groups:
            cols = group_cols[g]
            drops = []
            for _ in range(N_PERMUTATIONS):
                shuffled = X_test.copy()
                shuffled[:, cols] = X_test[rng.permutation(len(X_test))][:, cols]
                drops.append(full_acc - float(full.score(shuffled, y_test)))
            group_rows.append(
                base
                | {
                    "group": g,
                    "n_features": len(cols),
                    "full_accuracy": full_acc,
                    "permutation_drop": float(np.mean(drops)),
                    "only_accuracy": _fit_score(X, y, train, test, cols),
                    "without_accuracy": _fit_score(
                        X, y, train, test, np.setdiff1d(all_cols, cols)
                    ),
                }
            )

        for k in ks:
            acc = full_acc if k == len(codes) else _fit_score(X, y, train, test, order[:k])
            curve_rows.append(base | {"k": k, "accuracy": acc})

    log.info(
        "%s  L=%d: %d %ss, full accuracy %.3f",
        lang,
        length,
        len({r[split_col] for r in curve_rows}),
        split_col,
        np.mean([r["full_accuracy"] for r in group_rows]) if group_rows else float("nan"),
    )
    return group_rows, feature_rows, curve_rows
