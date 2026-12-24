"""The ``summary``, ``compare``, ``friedman`` and ``groups`` commands of ``stats.py``, writing to ``results/stats/``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from authorship import paths, tracking
from authorship.config import TAG_RE
from authorship.corpus.manifest import file_sha256
from authorship.plotting import METRIC_LABEL, MODE_LABEL, plot_cd, plot_summary
from authorship.seed import RANDOM_SEED
from authorship.stats import (
    ALPHA,
    block_scores,
    compare,
    compare_languages,
    friedman_nemenyi,
    join_predictions,
    length_groups,
    load_predictions,
    plateau_length,
    success,
    summarize,
)

DEFAULT_INPUTS = [paths.RESULTS_DIR / "predictions.csv", paths.RESULTS_DIR / "predictions_cross_book.csv"]

log = logging.getLogger(__name__)


def default_label(path: Path) -> str:
    return "all_features" if path.resolve().parent == paths.RESULTS_DIR else path.resolve().parent.name


def resolve_labels(files: list[Path], labels: list[str] | None) -> list[str]:
    labels = labels or [default_label(p) for p in files]
    if len(labels) != len(files):
        raise SystemExit("give one --labels entry per input file")
    for label in labels:
        if not TAG_RE.fullmatch(label):
            raise SystemExit(f"label {label!r}: use 1-64 letters, digits, '_', '-' or '.'")
    if len(set(labels)) != len(labels):
        raise SystemExit(f"labels must differ ({labels}); pass --labels")
    return labels


def _input_record(files: list[Path], labels: list[str]) -> list[dict]:
    return [
        {"label": lab, "path": paths.shown(p), "sha256": file_sha256(p)} for p, lab in zip(files, labels, strict=True)
    ]


def _write_record(record, stem, inputs, labels, outputs, args, results=None) -> None:
    settings = {"bootstrap_unit": args.unit, "n_boot": args.n_boot, "alpha": ALPHA,
                "random_seed": RANDOM_SEED}
    if args.command == "friedman":
        settings |= {"metric": args.metric, "mode": args.mode, "only": args.only}
    tracking.save_record(
        paths.STATS_DIR / f"run_{stem}.json",
        record | {"command": args.command, "inputs": _input_record(inputs, labels),
                  "settings": settings, "outputs": outputs, "results": results},
        args.mlflow,
    )


def cmd_summary(args: argparse.Namespace, record: dict) -> None:
    out_dir = paths.STATS_DIR
    inputs = args.inputs or [p for p in DEFAULT_INPUTS if p.is_file()]
    if not inputs:
        raise SystemExit("no predictions files; run experiment.py first")
    df = pd.concat([load_predictions(p) for p in inputs], ignore_index=True)
    summary, reps = summarize(df, args.unit, args.n_boot)
    languages, languages_overall = compare_languages(summary, reps)

    summary.to_csv(out_dir / "summary.csv", index=False)
    languages.to_csv(out_dir / "languages.csv", index=False)
    languages_overall.to_csv(out_dir / "languages_overall.csv", index=False)
    plot_summary(summary, args.unit, out_dir / "accuracy_ci.png")

    plateaus = {
        f"{mode}/{lang}": plateau_length(s) for (mode, lang), s in summary.groupby(["mode", "language"])
    }
    for key, length in plateaus.items():
        log.info("%s: accuracy not significantly below the longest length from L=%d", key, length)
    log.info("English vs. Ukrainian over lengths:\n%s", languages_overall.round(4).to_string(index=False))
    outputs = ["summary.csv", "languages.csv", "languages_overall.csv", "accuracy_ci.png"]
    _write_record(record, "summary", inputs, [p.stem for p in inputs], outputs, args,
                  {"plateau_length": plateaus})


def cmd_compare(args: argparse.Namespace, record: dict) -> None:
    out_dir = paths.STATS_DIR
    labels = resolve_labels(args.files, args.labels)
    joined = join_predictions({lab: load_predictions(p) for lab, p in zip(labels, args.files, strict=True)})
    per_length, overall = compare(joined, labels[0], labels[1], args.unit, args.n_boot)
    stem = f"compare_{labels[0]}_vs_{labels[1]}"
    per_length.to_csv(out_dir / f"{stem}.csv", index=False)
    overall.to_csv(out_dir / f"{stem}_overall.csv", index=False)

    n_sig = per_length.groupby(["mode", "language"])["mcnemar_p_holm"].apply(lambda p: int((p < ALPHA).sum()))
    log.info("%s minus %s over lengths:\n%s", labels[1], labels[0], overall.round(4).to_string(index=False))
    log.info("lengths with a significant McNemar test (Holm):\n%s", n_sig.to_string())
    _write_record(record, stem, args.files, labels, [f"{stem}.csv", f"{stem}_overall.csv"], args)


def cmd_friedman(args: argparse.Namespace, record: dict) -> None:
    out_dir = paths.STATS_DIR
    if len(args.files) < 3:
        raise SystemExit("friedman needs at least three prediction files; use compare for two")
    labels = resolve_labels(args.files, args.labels)
    frames = {}
    for lab, p in zip(labels, args.files, strict=True):
        f = load_predictions(p)
        f = f[f["mode"] == args.mode]
        if args.only:
            f = f[f["language"] == args.only]
        frames[lab] = f
    joined = join_predictions(frames)
    blocks = block_scores(joined, labels, args.metric)
    test, pairs = friedman_nemenyi(blocks[labels].to_numpy(), labels)

    stem = f"friedman_{args.name}"
    blocks.to_csv(out_dir / f"{stem}_blocks.csv", index=False)
    pairs.to_csv(out_dir / f"{stem}_nemenyi.csv", index=False)
    plot_cd(
        test["mean_rank"], test["critical_difference"],
        f"{METRIC_LABEL[args.metric]}, {MODE_LABEL.get(args.mode, args.mode)}, {test['n_blocks']} блоків: "
        f"Фрідман p = {test['friedman_p']:.2g}, Немені α = {ALPHA}",
        out_dir / f"{stem}_cd.png",
    )
    log.info(
        "Friedman / Nemenyi:\n%s",
        "\n".join(f"  {k}: {v:.4g}" for k, v in test.items() if k != "mean_rank"),
    )
    log.info("mean ranks (1 = best): %s", test["mean_rank"])
    log.info("pairs:\n%s", pairs.round(4).to_string(index=False))
    _write_record(record, stem, args.files, labels,
                  [f"{stem}_blocks.csv", f"{stem}_nemenyi.csv", f"{stem}_cd.png"], args, {"test": test})


def cmd_groups(args: argparse.Namespace, record: dict) -> None:
    if len(args.files) < 2:
        raise SystemExit("groups needs at least one stream and the hybrid")
    labels = resolve_labels(args.files, args.labels)
    *streams, hybrid = labels
    joined = join_predictions({lab: load_predictions(p) for lab, p in zip(labels, args.files, strict=True)})
    groups = length_groups(joined, streams, hybrid, args.unit, args.n_boot)
    met = success(groups)
    stem = f"groups_{args.name}"
    groups.to_csv(paths.STATS_DIR / f"{stem}.csv", index=False)
    log.info("%s against each stream, by group of lengths:\n%s", hybrid,
             groups.drop(columns=["hybrid"]).round(3).to_string(index=False))
    log.info("macro-F1 not below the best stream in any group, higher in at least one: %s", met)
    _write_record(record, stem, args.files, labels, [f"{stem}.csv"], args, {"success": met})


COMMANDS = {"summary": cmd_summary, "compare": cmd_compare, "friedman": cmd_friedman, "groups": cmd_groups}


def run(args: argparse.Namespace, record: dict) -> int:
    paths.STATS_DIR.mkdir(parents=True, exist_ok=True)
    COMMANDS[args.command](args, record)
    log.info("wrote %s", paths.STATS_DIR.relative_to(paths.ROOT))
    return 0
