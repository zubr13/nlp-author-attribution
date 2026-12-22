"""Compare the predictions committed at a git revision with the ones in the working tree.

Used when a result is recomputed in another environment (``docs/adr/0022``):
it reports, per predictions file and language, how many test chunks got a
different prediction, how many only one side got right, the exact McNemar p
of that split, and the accuracy on both sides::

    python tools/compare_runs.py 51d1e3d                      # every predictions*.csv under results/
    python tools/compare_runs.py 51d1e3d results/predictions.csv

A chunk is matched by its split cell (mode, language, length, fold, round)
and ``text_sha256``; files whose chunks do not match one to one are reported
as such, since then they were not computed on the same split.
"""

from __future__ import annotations

import argparse
import io
import subprocess  # noqa: S404 (git only, fixed arguments)
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

KEY = ["mode", "language", "length", "fold", "round", "text_sha256"]
ROOT = Path(__file__).resolve().parent.parent


def compare(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """One row per language: matched chunks, changed predictions, McNemar p, accuracy before and after."""
    old, new = (d.assign(fold=d["fold"].fillna(-1), round=d["round"].fillna(-1)) for d in (old, new))
    m = old.merge(new, on=KEY + ["author"], suffixes=("_old", "_new"), validate="one_to_one")
    rows = []
    for lang, g in m.groupby("language"):
        right_old = g["predicted_old"] == g["author"]
        right_new = g["predicted_new"] == g["author"]
        only_old, only_new = int((right_old & ~right_new).sum()), int((right_new & ~right_old).sum())
        n_old, n_new = int((old["language"] == lang).sum()), int((new["language"] == lang).sum())
        rows.append(
            {
                "language": lang,
                "chunks": len(g),
                "unmatched": n_old + n_new - 2 * len(g),
                "changed": int((g["predicted_old"] != g["predicted_new"]).sum()),
                "right_only_before": only_old,
                "right_only_now": only_new,
                "mcnemar_p": binomtest(only_old, only_old + only_new).pvalue if only_old + only_new else 1.0,
                "accuracy_before": right_old.mean(),
                "accuracy_now": right_new.mean(),
            }
        )
    return pd.DataFrame(rows)


def git_show(rev: str, path: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", "show", f"{rev}:{path}"], cwd=ROOT, check=True, capture_output=True, text=True  # noqa: S607
    ).stdout


def changed_predictions(rev: str) -> list[str]:
    out = subprocess.run(  # noqa: S603
        ["git", "diff", "--name-only", rev, "--", "results/"], cwd=ROOT, check=True, capture_output=True, text=True  # noqa: S607
    ).stdout
    return sorted(p for p in out.split() if Path(p).name.startswith("predictions") and p.endswith(".csv"))


def report(rev: str, files: list[str]) -> str:
    lines = [
        f"| File | Language | Chunks | Changed | Right only at `{rev}` | Right only now | McNemar p "
        f"| Accuracy at `{rev}` | Accuracy now |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in files:
        old = pd.read_csv(io.StringIO(git_show(rev, f)))
        new = pd.read_csv(ROOT / f)
        for r in compare(old, new).itertuples():
            note = f" ({r.unmatched} unmatched)" if r.unmatched else ""
            lines.append(
                f"| `{f}` | {r.language} | {r.chunks}{note} | {r.changed} | {r.right_only_before} "
                f"| {r.right_only_now} | {r.mcnemar_p:.2f} | {r.accuracy_before:.4f} | {r.accuracy_now:.4f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("rev", help="git revision holding the earlier predictions")
    p.add_argument("files", nargs="*", help="predictions files (default: every changed predictions*.csv in results/)")
    args = p.parse_args(argv)
    sys.stdout.write(report(args.rev, args.files or changed_predictions(args.rev)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
