"""Statistical evaluation of saved predictions (no retraining).

Reads the ``predictions[_cross_book].csv`` files written by ``experiment.py``
(the predicted author of every test chunk) and writes to ``results/stats/``:

``summary``
    Accuracy and macro-F1 per mode, language and length, pooled over folds
    or rounds, with 95% bootstrap intervals; the gap to the longest length
    (where accuracy stops improving); English vs. Ukrainian per length and a
    Wilcoxon signed-rank test over lengths; a plot with interval bands.
``compare A B``
    Two prediction files on the same splits (e.g. all features vs. a
    feature set): per length the difference B - A with a paired bootstrap
    interval and an exact McNemar test (Holm-corrected over lengths), and a
    Wilcoxon signed-rank test over lengths.
``friedman A B C ...``
    Three or more prediction files: Friedman test over (language, length,
    fold/round) blocks, Nemenyi post-hoc test, critical difference and a
    critical-difference diagram (Demsar, 2006).
``groups A B ... HYBRID``
    The last file against each of the others, with the test chunks pooled
    over four groups of lengths (100-450, 500-900, 1000-1250, 1500-3000
    words): macro-F1, the paired bootstrap interval of the difference, and
    the accuracy of an oracle that always picks a right stream. Says whether
    the hybrid meets the dissertation's criterion: macro-F1 not below the
    best stream in any group and higher in at least one.

Bootstrap: whole books are resampled within each author by default
(``--unit book``), because chunks of one book are not independent;
``--unit chunk`` resamples single chunks and gives narrower intervals.
The tests are in ``authorship/stats.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from authorship import config, logs, run_record
from authorship.runs import stats
from authorship.stats import N_BOOT


def _n_boot(value: str) -> int:
    n = int(value)
    if not 100 <= n <= 100_000:
        raise argparse.ArgumentTypeError("use 100-100000 resamples")
    return n


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--unit", choices=["book", "chunk"], default="book",
                        help="bootstrap resampling unit (default: book, within each author)")
    common.add_argument("--n-boot", type=_n_boot, default=N_BOOT, help=f"bootstrap resamples (default {N_BOOT})")
    config.add_mlflow_argument(common)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("summary", parents=[common], help="intervals per length, EN vs. UK")
    s.add_argument("--inputs", type=Path, nargs="+", help="predictions files (default: results/predictions*.csv)")

    c = sub.add_parser("compare", parents=[common], help="two settings on the same splits")
    c.add_argument("files", type=Path, nargs=2, metavar="PREDICTIONS_CSV")
    c.add_argument("--labels", nargs=2, help="names of the two settings (default: folder names)")

    f = sub.add_parser("friedman", parents=[common], help="three or more settings")
    f.add_argument("files", type=Path, nargs="+", metavar="PREDICTIONS_CSV")
    f.add_argument("--labels", nargs="+", help="names of the settings (default: folder names)")
    f.add_argument("--name", type=config.tag, default="settings", help="output name (default: settings)")
    f.add_argument("--metric", choices=["accuracy", "macro_f1"], default="accuracy")
    f.add_argument("--mode", choices=["cross_book", "within_book"], default="cross_book")
    f.add_argument("--only", choices=["en", "uk"], help="one language only")

    g = sub.add_parser("groups", parents=[common], help="a hybrid against its streams, by group of lengths")
    g.add_argument("files", type=Path, nargs="+", metavar="PREDICTIONS_CSV", help="the streams, then the hybrid")
    g.add_argument("--labels", nargs="+", help="names of the settings (default: folder names)")
    g.add_argument("--name", type=config.tag, default="hybrid", help="output name (default: hybrid)")
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    args = build_parser(prog).parse_args(argv)
    return stats.run(args, run_record.start("stats.py", argv))

