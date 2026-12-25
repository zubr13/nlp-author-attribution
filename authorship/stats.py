"""Statistical evaluation of saved predictions (no retraining).

- Accuracy and macro-F1 with 95% bootstrap intervals, pooled over folds or
  rounds; the gap to the longest length; English vs. Ukrainian per length.
- Two settings on the same splits: paired bootstrap differences, exact
  McNemar tests (Holm-corrected over lengths), Wilcoxon over lengths.
- Three or more settings: Friedman test over (language, length, fold/round)
  blocks, Nemenyi post-hoc test and critical difference (Demsar, 2006).
- A hybrid against the methods it combines, pooled over groups of lengths:
  the dissertation's success criterion, and the oracle of those methods.

Bootstrap: whole books are resampled within each author (``unit="book"``),
because chunks of one book are not independent; ``unit="chunk"`` resamples
single chunks and gives narrower intervals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from authorship.seed import stable_seed

GROUP = ["mode", "language", "length"]
KEYS = [*GROUP, "split", "text_sha256", "book", "author"]
REQUIRED = {"mode", "language", "length", "fold", "round", "text_sha256", "book", "author", "predicted"}
# (first, last) length of the groups in the dissertation's success criterion
LENGTH_GROUPS = ((100, 450), (500, 900), (1000, 1250), (1500, 3000))
N_BOOT = 2000
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"{path}: not found; run experiment.py first")
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: not a predictions file (missing columns {sorted(missing)})")
    df["split"] = df["fold"].fillna(df["round"]).astype(int)
    return df


def join_predictions(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per test chunk with a ``pred_<label>`` column per file.

    Only (mode, language, length) groups present in every file are kept, and
    within them the files must have exactly the same test chunks.
    """
    shared = set.intersection(
        *(set(f[GROUP].itertuples(index=False, name=None)) for f in frames.values())
    )
    if not shared:
        raise SystemExit("the files share no (mode, language, length)")
    joined: pd.DataFrame | None = None
    for label, f in frames.items():
        keep = [t in shared for t in f[GROUP].itertuples(index=False, name=None)]
        part = f.loc[keep, [*KEYS, "predicted"]].rename(columns={"predicted": f"pred_{label}"})
        if joined is None:
            joined = part
            continue
        joined = joined.merge(part, on=KEYS, how="outer", indicator=True)
        n_diff = int((joined["_merge"] != "both").sum())
        if n_diff:
            raise SystemExit(
                f"{label}: {n_diff} test chunks differ from the other files; "
                "compare only runs on the same corpus version and splits"
            )
        joined = joined.drop(columns="_merge")
    if joined is None:
        raise SystemExit("no prediction files given")
    return joined.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bootstrap over books or chunks, stratified by author
# ---------------------------------------------------------------------------


def _clusters(g: pd.DataFrame, unit: str) -> tuple[np.ndarray, np.ndarray]:
    """Cluster index of every row, and the author (stratum) of every cluster."""
    key = g["book"].to_numpy() if unit == "book" else np.arange(len(g))
    cid, _ = pd.factorize(pd.Series(key))
    strata, _ = pd.factorize(g.groupby(cid, sort=True)["author"].first())
    return cid, strata


def _count_matrix(g: pd.DataFrame, cid: np.ndarray, n_clusters: int, authors: list[str], pred_col: str) -> np.ndarray:
    """Per cluster: n, n_correct, then true positives, predicted and true
    counts for every author, so that any resample is a weighted row sum."""
    index = {a: i for i, a in enumerate(authors)}
    c = len(authors)
    true = g["author"].map(index).to_numpy()
    pred = g[pred_col].map(index).to_numpy()
    hit = true == pred
    m = np.zeros((n_clusters, 2 + 3 * c))
    np.add.at(m[:, 0], cid, 1)
    np.add.at(m[:, 1], cid[hit], 1)
    np.add.at(m, (cid[hit], 2 + true[hit]), 1)
    np.add.at(m, (cid, 2 + c + pred), 1)
    np.add.at(m, (cid, 2 + 2 * c + true), 1)
    return m


def _metrics(sums: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy and macro-F1 (authors present in the test set) per row of sums."""
    acc = sums[:, 1] / sums[:, 0]
    tp, n_pred, n_true = sums[:, 2 : 2 + c], sums[:, 2 + c : 2 + 2 * c], sums[:, 2 + 2 * c :]
    denom = n_pred + n_true
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = n_true > 0
    return acc, (f1 * present).sum(axis=1) / present.sum(axis=1)


def _weights(strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """How often each cluster is drawn in each replicate (within its stratum)."""
    w = np.zeros((n_boot, len(strata)))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        w[:, idx] = (draws[..., None] == np.arange(len(idx))).sum(axis=1)
    return w


def _ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def boot_p(diff: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a difference of zero."""
    return min(1.0, 2 * min(float(np.mean(diff <= 0)), float(np.mean(diff >= 0))))


def bootstrap_group(
    g: pd.DataFrame, pred_cols: list[str], unit: str, n_boot: int, seed_key: tuple
) -> dict[str, tuple[float, float, np.ndarray, np.ndarray]]:
    """Point accuracy, point macro-F1 and their replicates for each prediction
    column, all on the same resamples (so differences are paired)."""
    authors = sorted(set(g["author"]).union(*(set(g[c]) for c in pred_cols)))
    cid, strata = _clusters(g, unit)
    rng = np.random.default_rng(stable_seed("stats", unit, *seed_key))
    w = _weights(strata, n_boot, rng)
    out = {}
    for col in pred_cols:
        m = _count_matrix(g, cid, len(strata), authors, col)
        acc0, f10 = _metrics(m.sum(axis=0, keepdims=True), len(authors))
        acc, f1 = _metrics(w @ m, len(authors))
        out[col] = (float(acc0[0]), float(f10[0]), acc, f1)
    return out


def holm(p: list[float] | np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def wilcoxon_over_lengths(diffs: np.ndarray) -> float:
    return float(st.wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def summarize(df: pd.DataFrame, unit: str, n_boot: int) -> tuple[pd.DataFrame, dict]:
    rows, reps = [], {}
    for key, g in df.groupby(GROUP, sort=True):
        acc0, f10, acc, f1 = bootstrap_group(g, ["predicted"], unit, n_boot, key)["predicted"]
        reps[key] = (acc, f1)
        rows.append(
            dict(zip(GROUP, key, strict=True))
            | {
                "n_test": len(g),
                "n_books": g["book"].nunique(),
                "accuracy": acc0,
                "accuracy_lo": _ci(acc)[0],
                "accuracy_hi": _ci(acc)[1],
                "macro_f1": f10,
                "macro_f1_lo": _ci(f1)[0],
                "macro_f1_hi": _ci(f1)[1],
            }
        )
    summary = pd.DataFrame(rows)

    point = summary.set_index(GROUP)["accuracy"]
    gaps = []
    for (mode, lang), s in summary.groupby(["mode", "language"]):
        longest = (mode, lang, s["length"].max())
        for length in s["length"]:
            d = reps[longest][0] - reps[(mode, lang, length)][0]
            lo, hi = _ci(d)
            gaps.append({
                "mode": mode, "language": lang, "length": length,
                "gap_to_longest": point[longest] - point[(mode, lang, length)],
                "gap_lo": lo, "gap_hi": hi,
            })
    return summary.merge(pd.DataFrame(gaps), on=GROUP), reps


def plateau_length(s: pd.DataFrame) -> int:
    """Shortest length from which no longer-or-equal length is significantly
    below the longest one (gap interval includes 0)."""
    s = s.sort_values("length")
    ok = (s["gap_lo"] <= 0).to_numpy()
    for i in range(len(s)):
        if ok[i:].all():
            return int(s["length"].iloc[i])
    return int(s["length"].iloc[-1])


def compare_languages(summary: pd.DataFrame, reps: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, overall = [], []
    for mode, s in summary.groupby("mode"):
        en = s[s["language"] == "en"].set_index("length")
        uk = s[s["language"] == "uk"].set_index("length")
        lengths = sorted(set(en.index) & set(uk.index))
        if not lengths:
            continue
        part = []
        for length in lengths:
            row = {"mode": mode, "length": length}
            for metric, i in (("accuracy", 0), ("macro_f1", 1)):
                d = reps[(mode, "en", length)][i] - reps[(mode, "uk", length)][i]
                lo, hi = _ci(d)
                row |= {
                    f"{metric}_en": en.at[length, metric],
                    f"{metric}_uk": uk.at[length, metric],
                    f"{metric}_diff": en.at[length, metric] - uk.at[length, metric],
                    f"{metric}_diff_lo": lo,
                    f"{metric}_diff_hi": hi,
                    f"{metric}_p": boot_p(d),
                }
            part.append(row)
        part = pd.DataFrame(part)
        for metric in ("accuracy", "macro_f1"):
            part[f"{metric}_p_holm"] = holm(part[f"{metric}_p"])
            diffs = part[f"{metric}_diff"].to_numpy()
            overall.append({
                "mode": mode, "metric": metric, "n_lengths": len(diffs),
                "mean_diff_en_minus_uk": float(diffs.mean()),
                "n_en_higher": int((diffs > 0).sum()),
                "n_significant_holm": int((part[f"{metric}_p_holm"] < ALPHA).sum()),
                "wilcoxon_p": wilcoxon_over_lengths(diffs),
            })
        rows.append(part)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(overall)


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


def compare(joined: pd.DataFrame, a: str, b: str, unit: str, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ca, cb = f"pred_{a}", f"pred_{b}"
    rows = []
    for key, g in joined.groupby(GROUP, sort=True):
        boot = bootstrap_group(g, [ca, cb], unit, n_boot, key)
        row = dict(zip(GROUP, key, strict=True)) | {"a": a, "b": b, "n_test": len(g)}
        for metric, i, j in (("accuracy", 0, 2), ("macro_f1", 1, 3)):
            d = np.asarray(boot[cb][j]) - np.asarray(boot[ca][j])
            lo, hi = _ci(d)
            row |= {
                f"{metric}_a": boot[ca][i],
                f"{metric}_b": boot[cb][i],
                f"{metric}_diff": boot[cb][i] - boot[ca][i],
                f"{metric}_diff_lo": lo,
                f"{metric}_diff_hi": hi,
            }
        hit_a, hit_b = g[ca] == g["author"], g[cb] == g["author"]
        only_a, only_b = int((hit_a & ~hit_b).sum()), int((~hit_a & hit_b).sum())
        row |= {
            "only_a_correct": only_a,
            "only_b_correct": only_b,
            "mcnemar_p": float(st.binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0,
        }
        rows.append(row)
    per_length = pd.DataFrame(rows)

    overall = []
    for (mode, lang), s in per_length.groupby(["mode", "language"]):
        per_length.loc[s.index, "mcnemar_p_holm"] = holm(s["mcnemar_p"])
        for metric in ("accuracy", "macro_f1"):
            diffs = s[f"{metric}_diff"].to_numpy()
            overall.append({
                "mode": mode, "language": lang, "metric": metric, "a": a, "b": b,
                "n_lengths": len(diffs), "mean_diff_b_minus_a": float(diffs.mean()),
                "n_b_higher": int((diffs > 0).sum()), "n_b_lower": int((diffs < 0).sum()),
                "wilcoxon_p": wilcoxon_over_lengths(diffs),
            })
    return per_length, pd.DataFrame(overall)


# ---------------------------------------------------------------------------
# friedman
# ---------------------------------------------------------------------------


def block_scores(joined: pd.DataFrame, labels: list[str], metric: str) -> pd.DataFrame:
    """One row per (mode, language, length, fold/round), one column per setting."""
    from sklearn.metrics import f1_score

    def score(g: pd.DataFrame, col: str) -> float:
        if metric == "accuracy":
            return float((g[col] == g["author"]).mean())
        return float(f1_score(g["author"], g[col], labels=np.unique(g["author"]), average="macro", zero_division=0))

    rows = []
    for key, g in joined.groupby([*GROUP, "split"], sort=True):
        rows.append(dict(zip([*GROUP, "split"], key, strict=True)) | {lab: score(g, f"pred_{lab}") for lab in labels})
    return pd.DataFrame(rows)


def friedman_nemenyi(scores: np.ndarray, labels: list[str]) -> tuple[dict, pd.DataFrame]:
    n, k = scores.shape
    chi2, p = st.friedmanchisquare(*scores.T)
    ranks = np.apply_along_axis(lambda r: st.rankdata(-r), 1, scores)
    mean_rank = ranks.mean(axis=0)
    ff_denominator = n * (k - 1) - chi2
    ff = (n - 1) * chi2 / ff_denominator if ff_denominator > 0 else np.inf
    se = np.sqrt(k * (k + 1) / (6 * n))
    q_alpha = st.studentized_range.ppf(1 - ALPHA, k, np.inf) / np.sqrt(2)
    test = {
        "n_blocks": n, "k": k,
        "friedman_chi2": float(chi2), "friedman_p": float(p),
        "iman_davenport_F": float(ff),
        "iman_davenport_p": float(st.f.sf(ff, k - 1, (k - 1) * (n - 1))),
        "nemenyi_q_alpha": float(q_alpha),
        "critical_difference": float(q_alpha * se),
        "mean_rank": dict(zip(labels, mean_rank.round(4).tolist(), strict=True)),
    }
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(mean_rank[i] - mean_rank[j])
            pairs.append({
                "a": labels[i], "b": labels[j],
                "mean_rank_a": mean_rank[i], "mean_rank_b": mean_rank[j],
                "rank_diff": diff,
                "nemenyi_p": float(st.studentized_range.sf(diff / se * np.sqrt(2), k, np.inf)),
                "significant": bool(diff > q_alpha * se),
            })
    return test, pd.DataFrame(pairs)


# ---------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------


def length_groups(joined: pd.DataFrame, streams: list[str], hybrid: str, unit: str, n_boot: int) -> pd.DataFrame:
    """The ``hybrid`` against each of ``streams`` in every group of :data:`LENGTH_GROUPS`.

    One row per mode, language, group and stream: both macro-F1 scores over
    the pooled test chunks of the group, their difference with a paired
    bootstrap interval, and ``oracle_accuracy``, the share of chunks that at
    least one stream gets right (the most any choice between them can reach).
    """
    rows = []
    for (mode, lang), part in joined.groupby(["mode", "language"], sort=True):
        for first, last in LENGTH_GROUPS:
            g = part[part["length"].between(first, last)]
            if g.empty:
                continue
            name = f"{first}-{last}"
            boot = bootstrap_group(g, [f"pred_{s}" for s in (*streams, hybrid)], unit, n_boot, (mode, lang, name))
            right = np.column_stack([g[f"pred_{s}"] == g["author"] for s in streams])
            h = boot[f"pred_{hybrid}"]
            for s in streams:
                b = boot[f"pred_{s}"]
                lo, hi = _ci(h[3] - b[3])
                rows.append({
                    "mode": mode, "language": lang, "lengths": name, "n_test": len(g),
                    "stream": s, "hybrid": hybrid,
                    "accuracy_stream": b[0], "accuracy_hybrid": h[0], "oracle_accuracy": float(right.any(axis=1).mean()),
                    "macro_f1_stream": b[1], "macro_f1_hybrid": h[1],
                    "macro_f1_diff": h[1] - b[1], "macro_f1_diff_lo": lo, "macro_f1_diff_hi": hi,
                })
    return pd.DataFrame(rows)


def success(groups: pd.DataFrame) -> dict[str, bool]:
    """The criterion per ``mode/language``: macro-F1 at least the best stream's in every group, higher in one."""
    out = {}
    for (mode, lang), g in groups.groupby(["mode", "language"]):
        margin = g.groupby("lengths")["macro_f1_diff"].min()
        out[f"{mode}/{lang}"] = bool((margin >= 0).all() and (margin > 0).any())
    return out


# ---------------------------------------------------------------------------
# margins
# ---------------------------------------------------------------------------


def period_summary(table: pd.DataFrame, methods: list[str], n_boot: int) -> pd.DataFrame:
    """Accuracy and macro-F1 of every method per period, all lengths pooled, with intervals over whole texts."""
    rows = []
    for period, g in table.groupby("period", sort=False):
        boot = bootstrap_group(g, [f"pred_{m}" for m in methods], "book", n_boot, ("margins", period))
        for m in methods:
            acc, f1, acc_reps, f1_reps = boot[f"pred_{m}"]
            (acc_lo, acc_hi), (f1_lo, f1_hi) = _ci(acc_reps), _ci(f1_reps)
            rows.append({"period": period, "method": m, "n_test": len(g), "n_texts": g["book"].nunique(),
                         "accuracy": acc, "accuracy_lo": acc_lo, "accuracy_hi": acc_hi,
                         "macro_f1": f1, "macro_f1_lo": f1_lo, "macro_f1_hi": f1_hi})
    return pd.DataFrame(rows)


def margins(
    periods: dict[str, pd.DataFrame], pairs: tuple[tuple[str, str], ...], n_boot: int
) -> pd.DataFrame:
    """For every pair ``(a, b)`` the margin of b over a in two sets of texts, and how much it changes.

    ``periods`` holds two joined prediction tables (:func:`join_predictions`),
    the reference first. All lengths are pooled and whole texts are resampled
    within each author, on their own in each set, because the sets share no
    text. ``change`` is the second margin minus the first.
    """
    (first, g1), (second, g2) = periods.items()
    labels = sorted({name for pair in pairs for name in pair})
    boot = {
        name: bootstrap_group(g, [f"pred_{s}" for s in labels], "book", n_boot, ("margins", name))
        for name, g in periods.items()
    }
    rows = []
    for a, b in pairs:
        for metric, point, reps in (("accuracy", 0, 2), ("macro_f1", 1, 3)):
            margin: dict[str, float] = {}
            diff: dict[str, np.ndarray] = {}
            row: dict = {"a": a, "b": b, "metric": metric}
            for name in (first, second):
                pa, pb = boot[name][f"pred_{a}"], boot[name][f"pred_{b}"]
                margin[name] = float(pb[point] - pa[point])
                diff[name] = np.asarray(pb[reps]) - np.asarray(pa[reps])
                lo, hi = _ci(diff[name])
                row |= {f"{name}_a": pa[point], f"{name}_b": pb[point], f"{name}_margin": margin[name],
                        f"{name}_lo": lo, f"{name}_hi": hi}
            change = diff[second] - diff[first]
            lo, hi = _ci(change)
            rows.append(row | {"change": margin[second] - margin[first], "change_lo": lo, "change_hi": hi,
                               "change_p": boot_p(change)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# contrasts (runs/topics.py)
# ---------------------------------------------------------------------------


def contrasts(table: pd.DataFrame, sums: dict[str, dict[str, float]], n_boot: int) -> pd.DataFrame:
    """Weighted sums of the accuracies (and macro-F1 scores) of prediction columns, with intervals over whole texts.

    ``sums`` names each one: ``{"loss": {"a": 1, "b": -1}}`` is the accuracy of
    ``pred_a`` minus that of ``pred_b``. Every column is scored on the same
    resamples, so the differences are paired.
    """
    columns = sorted({c for weights in sums.values() for c in weights})
    boot = bootstrap_group(table, [f"pred_{c}" for c in columns], "book", n_boot, ("contrasts",))
    rows = []
    for name, weights in sums.items():
        row: dict = {"name": name}
        for metric, point, reps in (("accuracy", 0, 2), ("macro_f1", 1, 3)):
            value = sum(w * float(boot[f"pred_{c}"][point]) for c, w in weights.items())
            draws = np.sum([w * np.asarray(boot[f"pred_{c}"][reps]) for c, w in weights.items()], axis=0)
            lo, hi = _ci(draws)
            row |= {metric: value, f"{metric}_lo": lo, f"{metric}_hi": hi, f"{metric}_p": boot_p(draws)}
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# explanations and probabilities (runs/explain.py)
# ---------------------------------------------------------------------------


def clustered_mean(values: pd.Series, clusters: pd.Series, strata: pd.Series, seed_key: tuple) -> tuple[float, float, float]:
    """The mean of ``values`` and its interval, resampling whole clusters (books) within each stratum (author)."""
    g = pd.DataFrame({"value": values, "book": clusters, "author": strata}).reset_index(drop=True)
    cid, stratum = _clusters(g, "book")
    sums = np.bincount(cid, weights=g["value"])
    counts = np.bincount(cid)
    w = _weights(stratum, N_BOOT, np.random.default_rng(stable_seed("stats", "mean", *seed_key)))
    low, high = _ci((w @ sums) / (w @ counts))
    return float(g["value"].mean()), low, high


def calibration(probabilities: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """How far the probabilities of every method can be believed, all lengths pooled.

    ``probabilities`` has one row per method and test chunk: ``top`` (the
    probability of the chosen author), ``right``, ``truth`` (that of the true
    one) and ``squared`` (the Brier score of the chunk). ``ece`` is the
    expected calibration error: the mean gap between ``top`` and the accuracy,
    over ``bins`` equal bins of ``top``.
    """
    rows = []
    for method, g in probabilities.groupby("method", sort=False):
        bin_of = np.minimum((g["top"] * bins).astype(int), bins - 1)
        gaps = g.groupby(bin_of)[["top", "right"]].sum()
        rows.append({"method": method, "n": len(g), "accuracy": g["right"].mean(), "mean_top": g["top"].mean(),
                     "log_loss": float(-np.log(g["truth"].clip(1e-12)).mean()), "brier": g["squared"].mean(),
                     "ece": float((gaps["top"] - gaps["right"]).abs().sum() / len(g))})
    return pd.DataFrame(rows)
