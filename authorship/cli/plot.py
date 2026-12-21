"""Render accuracy vs. length from ``results/all_results.csv`` (and optional cross-book)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from authorship import logs, paths, plotting

log = logging.getLogger("plot")


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        default=paths.RESULTS_DIR / "all_results.csv",
        help="primary CSV (usually within-book)",
    )
    p.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="optional second CSV to overlay (e.g. all_results_cross_book.csv)",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=paths.RESULTS_DIR / "accuracy_vs_length.png",
        help="output PNG",
    )
    args = p.parse_args(argv)

    if not args.input.exists():
        log.error("missing %s; run experiment.py", args.input)
        return 1
    f1 = pd.read_csv(args.input)
    if "mode" not in f1.columns:
        f1 = f1.copy()
        f1.insert(0, "mode", "within_book")
    frames: list[pd.DataFrame] = [f1]
    if args.compare and args.compare.exists():
        f2 = pd.read_csv(args.compare)
        if "mode" not in f2.columns:
            f2 = f2.copy()
            f2.insert(0, "mode", "cross_book")
        frames.append(f2)
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return 1
    agg = plotting.aggregate(df)
    log.info("aggregated:\n%s", agg.to_string(index=False))
    plotting.accuracy_vs_length(agg, args.output)
    log.info("saved %s", args.output)
    return 0

