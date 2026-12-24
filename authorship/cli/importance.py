"""Which StyloMetrix features drive accuracy, per language and text length.

Uses the same cached vectors, saved splits and Random Forest as
``experiment.py`` (default: ``cross_book``, i.e. on books unseen in training),
so it only reads the cache; run ``experiment.py`` first for the lengths you
want. For every fold or round (``authorship/interpretation.py``):

- Group permutation importance: accuracy drop on the test set when all
  features of one StyloMetrix group are shuffled together across test rows.
- Group ablation: accuracy of a model trained on that group only, and on all
  features except that group.
- Add-features curve: features ranked by the full model's impurity importance
  (computed on the training rows only), then a model on the top-k features
  for growing k.

``--method`` explains a late fusion of ``baselines.py`` instead (for example
``hybrid_weighted``, Ukrainian only): the learned weight of every block, and
the accuracy drop and the share of changed decisions when a whole block, or
one StyloMetrix group inside its block, is shuffled. Output in
``results/importance/<mode>/<method>/``: ``block_importance_<lang>.csv``, a
plot and a record.

Output in ``results/importance/<mode>/``, one set per language:
``group_importance_<lang>.csv``, ``feature_importance_<lang>.csv``,
``add_features_curve_<lang>.csv``, two plots and a ``run_<lang>.json`` record.
"""

from __future__ import annotations

import argparse

from authorship import config, logs, run_record
from authorship.models import FUSIONS, HYBRIDS
from authorship.runs import importance


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["en", "uk"], help="analyse one language only")
    p.add_argument("--lengths", type=int, nargs="+", help="override the length grid")
    p.add_argument(
        "--mode",
        choices=["cross_book", "within_book"],
        help="split to evaluate on (default: cross_book, books unseen in training)",
    )
    p.add_argument("--method", choices=["random_forest", *FUSIONS, *HYBRIDS],
                   help="the model to explain (default: random_forest)")
    config.add_parse_argument(p)
    config.add_mlflow_argument(p)
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    args, config_record = config.parse_args(build_parser(prog), config.ImportanceConfig, argv)
    record = run_record.start("feature_importance.py", argv) | {"config": config_record}
    return importance.run(args, record)

