"""The figures of the experiment (labels in Ukrainian), drawn without a display."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from authorship.models import METHODS  # noqa: E402

LANG_LABEL = {"en": "Англійська", "uk": "Українська"}
LANG_COLOR = {"en": "#1f77b4", "uk": "#d62728"}

# ``mode`` column from experiment / CSV: within_book, cross_book
MODE_LABEL: dict[str, str] = {
    "within_book": "внутрішньотекстова",
    "cross_book": "міжтекстова",
}

# Keys: (language, mode) using same strings as the CSV ``mode`` column
LINE_STYLE: dict[tuple[str, str], str | tuple] = {
    ("en", "within_book"): "solid",
    ("en", "cross_book"): (0, (5, 3)),
    ("uk", "within_book"): "solid",
    ("uk", "cross_book"): (0, (2, 2, 1, 2)),
}
METRIC_LABEL = {"accuracy": "точність", "macro_f1": "macro-F1"}
BLOCK_LABEL = {
    "char_svm": "Символьні n-грами", "logreg": "StyloMetrix", "neural_logreg": "Modern-LiBERTa",
}
CURVE_PLOT_LENGTHS = (100, 250, 500, 1000, 2000, 3000)


# ---------------------------------------------------------------------------
# Accuracy vs. length (plot.py)
# ---------------------------------------------------------------------------


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    gcols: list[str] = []
    if "mode" in df.columns:
        gcols.append("mode")
    gcols.extend(["language", "length"])
    a = (
        df.groupby(gcols, dropna=False)["accuracy"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    sortby = [c for c in gcols if c in a.columns]
    a = a.sort_values(sortby, na_position="last")
    a["std"] = a["std"].fillna(0.0)
    return a


def _mode_display(mode_val: object) -> str:
    s = str(mode_val)
    return MODE_LABEL.get(s, s.replace("_", " "))


def _plot_lines(ax, df_agg: pd.DataFrame, vary_linestyle: bool) -> None:
    if "mode" in df_agg.columns:
        for (m, lang), s in df_agg.groupby(["mode", "language"]):
            s = s.sort_values("length")
            l_s, m_s = str(lang), str(m)
            color = LANG_COLOR.get(l_s) or LANG_COLOR.get(lang, None)
            ls = (
                LINE_STYLE.get((l_s, m_s), "solid")
                if vary_linestyle
                else "solid"
            )
            label = f"{LANG_LABEL.get(l_s, l_s)}  ({_mode_display(m)})"
            ax.plot(
                s["length"],
                s["mean"],
                marker="o" if m_s == "within_book" else "s",
                linewidth=2,
                linestyle=ls,
                color=color,
                label=label,
            )
            ax.fill_between(
                s["length"],
                s["mean"] - s["std"],
                s["mean"] + s["std"],
                color=color,
                alpha=0.1,
            )
    else:
        for lang, s in df_agg.groupby("language"):
            s = s.sort_values("length")
            l_s = str(lang)
            c = LANG_COLOR.get(l_s) or LANG_COLOR.get(lang, None)
            ax.plot(
                s["length"],
                s["mean"],
                marker="o",
                linewidth=2,
                color=c,
                label=LANG_LABEL.get(l_s, l_s),
            )
            ax.fill_between(
                s["length"],
                s["mean"] - s["std"],
                s["mean"] + s["std"],
                color=c,
                alpha=0.12,
            )


def accuracy_vs_length(agg: pd.DataFrame, path: Path) -> None:
    """Mean accuracy (± std over folds or rounds) per length, from :func:`aggregate`."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    n_modes = agg["mode"].nunique() if "mode" in agg.columns else 1
    _plot_lines(ax, agg, vary_linestyle=n_modes > 1)

    ax.set_xlabel("Кількість слів")
    ax.set_ylabel("Точність")
    ax.set_title(
        "Залежність точності атрибуції автора від довжини тексту"
    )
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)

    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------------------
# Methods (baselines.py)
# ---------------------------------------------------------------------------


def plot_methods(folders: dict[str, Path], path: Path, lang: str | None = None) -> None:
    """Mean accuracy over folds or rounds per length, one line per result folder (by label), one panel per
    mode and language (only ``lang`` if given). The Random Forest's line is drawn wider."""
    rf_label = METHODS["random_forest"].label
    curves: dict[tuple[str, str], dict[str, pd.Series]] = {}
    for mode in ("within_book", "cross_book"):
        suffix = "" if mode == "within_book" else "_cross_book"
        for label, folder in folders.items():
            f = folder / f"all_results{suffix}.csv"
            if f.is_file():
                df = pd.read_csv(f)
                for language, part in df.groupby("language"):
                    if lang in (None, language):
                        curves.setdefault((mode, language), {})[label] = part.groupby("length")["accuracy"].mean()
    if not curves:
        return
    panels = sorted(curves, key=lambda k: (k[0] != "within_book", k[1]))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5), sharey=True, squeeze=False)
    for ax, (mode, language) in zip(axes[0], panels, strict=True):
        for label, s in curves[(mode, language)].items():
            ax.plot(s.index, s.values, marker="o", markersize=3, linewidth=2 if label == rf_label else 1.3,
                    label=label)
        ax.set_title(f"{LANG_LABEL[language]}, {MODE_LABEL[mode]}")
        ax.set_xlabel("Кількість слів")
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("Точність")
    axes[0][-1].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Feature importance (feature_importance.py)
# ---------------------------------------------------------------------------


def plot_groups(groups: pd.DataFrame, lang: str, mode: str, path: Path) -> None:
    agg = groups.groupby(["group", "length"], as_index=False).mean(numeric_only=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for g, s in agg.groupby("group"):
        left.plot(s["length"], s["permutation_drop"], marker="o", label=g)
        right.plot(s["length"], s["only_accuracy"], marker="o", label=g)
    full = agg.groupby("length", as_index=False)["full_accuracy"].first()
    right.plot(full["length"], full["full_accuracy"], color="black", linestyle="--", label="усі ознаки")
    left.axhline(0, color="grey", linewidth=0.8)
    left.set(title="Падіння точності при перемішуванні групи", xlabel="Кількість слів", ylabel="Падіння точності")
    right.set(title="Точність лише з однією групою", xlabel="Кількість слів", ylabel="Точність")
    for ax in (left, right):
        ax.grid(alpha=0.3)
    right.legend(fontsize=8)
    fig.suptitle(f"{LANG_LABEL[lang]}: внесок груп ознак ({MODE_LABEL[mode]})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_block_importance(table: pd.DataFrame, lang: str, mode: str, path: Path) -> None:
    """Share of decisions that change when a block (left) or a StyloMetrix group in it (right) is shuffled."""
    whole = table["group"].isna()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    parts = ((whole, "block", "Блок"), (~whole, "group", "Група ознак StyloMetrix"))
    for ax, (rows, by, title) in zip(axes, parts, strict=True):
        for label, s in table[rows].groupby(by, sort=False):
            mean = s.groupby("length")["changed"].mean()
            ax.plot(mean.index, mean.values, marker="o", label=BLOCK_LABEL.get(str(label), label))
        ax.set(title=title, xlabel="Кількість слів")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Частка змінених рішень")
    fig.suptitle(f"{LANG_LABEL[lang]}: на чому тримається злиття ({MODE_LABEL[mode]})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curve(curve: pd.DataFrame, lang: str, mode: str, path: Path) -> None:
    agg = curve.groupby(["length", "k"], as_index=False)["accuracy"].mean()
    lengths = [L for L in CURVE_PLOT_LENGTHS if L in set(agg["length"])] or sorted(set(agg["length"]))
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(lengths)))
    fig, ax = plt.subplots(figsize=(8, 5))
    for L, color in zip(lengths, colors, strict=True):
        s = agg[agg["length"] == L]
        ax.plot(s["k"], s["accuracy"], marker="o", color=color, label=f"{L} слів")
    ax.set_xscale("log")
    ax.set(
        title=f"{LANG_LABEL[lang]}: точність від кількості найважливіших ознак ({MODE_LABEL[mode]})",
        xlabel="Кількість ознак (за важливістю)",
        ylabel="Точність",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Statistics (stats.py)
# ---------------------------------------------------------------------------


def plot_summary(summary: pd.DataFrame, unit: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    for ax, metric, ylabel in zip(axes, ("accuracy", "macro_f1"), ("Точність", "Macro-F1"), strict=True):
        for (mode, lang), s in summary.groupby(["mode", "language"]):
            s = s.sort_values("length")
            color = LANG_COLOR.get(lang)
            ax.plot(
                s["length"], s[metric], color=color, linewidth=2,
                linestyle=LINE_STYLE.get((lang, mode), "solid"),
                marker="o" if mode == "within_book" else "s",
                label=f"{LANG_LABEL.get(lang, lang)} ({MODE_LABEL.get(mode, mode)})",
            )
            ax.fill_between(s["length"], s[f"{metric}_lo"], s[f"{metric}_hi"], color=color, alpha=0.12)
        ax.set(xlabel="Кількість слів", ylabel=ylabel, ylim=(0.0, 1.02))
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    resampled = "творів" if unit == "book" else "фрагментів"
    fig.suptitle(f"Точність і macro-F1 з 95% бутстреп-інтервалами (повторна вибірка {resampled})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cd(mean_rank: dict[str, float], cd: float, title: str, path: Path) -> None:
    """Critical-difference diagram: mean ranks (1 = best) with bars joining
    settings whose ranks differ by less than the critical difference."""
    names = sorted(mean_rank, key=lambda n: mean_rank[n])
    ranks = np.array([mean_rank[n] for n in names])
    k = len(names)
    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.35 * half))
    ax.hlines(0, 1, k, color="black")
    for r in range(1, k + 1):
        ax.vlines(r, 0, 0.08, color="black")
        ax.text(r, 0.12, str(r), ha="center", va="bottom", fontsize=9)
    ax.hlines(0.45, 1, 1 + cd, color="black", linewidth=2)
    ax.text(1 + cd / 2, 0.5, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)

    cliques: list[tuple[int, int]] = []
    for i in range(k):
        j = max(t for t in range(i, k) if ranks[t] - ranks[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n_clique, (i, j) in enumerate(cliques):
        y = -0.12 - 0.1 * n_clique
        ax.hlines(y, ranks[i] - 0.03, ranks[j] + 0.03, color="black", linewidth=3)

    base = -0.25 - 0.1 * len(cliques)
    for idx, (name, r) in enumerate(zip(names, ranks, strict=True)):
        left = idx < half
        y = base - 0.3 * (idx if left else k - 1 - idx)
        x_text = 0.6 if left else k + 0.4
        ax.plot([r, r, x_text], [0, y, y], color="grey", linewidth=0.8)
        ax.text(x_text - 0.05 if left else x_text + 0.05, y, f"{name} ({r:.2f})",
                ha="right" if left else "left", va="center", fontsize=9)
    ax.set_xlim(-1.5, k + 2.5)
    ax.set_ylim(base - 0.3 * half, 0.8)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
