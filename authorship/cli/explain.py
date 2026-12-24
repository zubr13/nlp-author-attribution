"""What the decisions of the readable model rest on, and whether that explanation is true (ADR 0028).

    authorship explain run
    authorship explain removal

Both explain ``readable_gated`` (``authorship baselines``) on Ukrainian books
unseen in training: n-grams and StyloMetrix decide, and the neural model
corrects the decisions they are unsure about. ``run`` only reads the feature
cache and writes to ``results/explain/``:

- ``decisions.csv``: for every held-out text the part of n-grams, StyloMetrix
  and the neural model in the lead of the chosen author over the second one,
  and the n-grams split into punctuation, function words, endings, stems,
  names and n-grams across two words;
- ``summary.csv``: the same per group of lengths, with the share of decisions
  that the neural model changed;
- ``calibration.csv``: how far the probabilities can be believed;
- ``stability.csv``: whether two texts by one author get similar explanations.

``removal`` deletes the words and sentences that the explanations name, decides
again, and compares that with deleting random ones (``removal.csv``). At
``--model-lengths`` the shortened texts go through StyloMetrix and the neural
model too, which needs both language models and takes most of the time.
"""

from __future__ import annotations

import argparse

from authorship import config, logs, run_record
from authorship.runs import explain

REMOVAL_LENGTHS = [200, 500, 1000]


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["run", "removal"])
    p.add_argument("--lengths", type=int, nargs="+",
                   help="text lengths in words (default: the whole grid; for removal: 200 500 1000)")
    p.add_argument("--model-lengths", type=int, nargs="*", default=[500],
                   help="lengths at which removal decides again with all three blocks (default: 500)")
    p.add_argument("--workers", type=int, default=2, help="processes (default: 2)")
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    config.add_mlflow_argument(p)
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    args = build_parser(prog).parse_args(argv)
    if args.lengths is None:
        args.lengths = list(config.DEFAULT_LENGTHS) if args.action == "run" else REMOVAL_LENGTHS
    record = run_record.start("explain", argv)
    return (explain.run if args.action == "run" else explain.removal)(args, record)
