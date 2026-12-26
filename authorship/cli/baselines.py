"""Baselines on the same chunks and saved splits as ``experiment.py``.

Each method is evaluated on the saved ``within_book`` / ``cross_book``
splits, so its test chunks are exactly those of the Random Forest run and
``stats.py compare`` / ``friedman`` can test the methods against each other.
Only the StyloMetrix cache is read (it also defines the chunks left out for
NaN features); run ``experiment.py`` first.

On StyloMetrix features (does the conclusion depend on Random Forest?):

- ``logreg``: standardized features, multinomial logistic regression.
- ``hgb``: scikit-learn's histogram gradient boosting.

On the chunk text (are StyloMetrix features needed at all?):

- ``char_svm``: TF-IDF of character 2-4-grams (case and punctuation kept,
  sublinear tf), linear SVM.
- ``delta``: Burrows' Delta on the most frequent words of the training
  chunks.

On both (does StyloMetrix add anything beyond character n-grams?), only with
``--methods`` or ``--config configs/baselines/fusion.yaml``:

- ``fusion_mean``, ``fusion_weighted``, ``fusion_stacking``: the char SVM
  (Platt-scaled probabilities) and the StyloMetrix logistic regression,
  their probabilities averaged, averaged with weights, or stacked
  (``authorship/fusion.py``); also plotted in
  ``results/baselines/accuracy_fusion.png`` against each model alone.

With the neural embeddings as a third block (Ukrainian only; does the
pretrained encoder add anything to both?), only with ``--methods`` or
``--config configs/baselines/hybrid.yaml``:

- ``hybrid_mean``, ``hybrid_weighted``, ``hybrid_stacking``: the two blocks
  above and logistic regression on the embeddings.
- ``hybrid_char_neural``, ``hybrid_style_neural``: weighted, without
  StyloMetrix and without the char n-grams.

They read the neural cache as well (``experiment.py --extractor neural --only
uk`` fills it) and are plotted in ``results/baselines/accuracy_hybrid.png``.

With the n-grams and StyloMetrix as a base that a person can read, and the
neural model as a correction of it (``authorship/additive.py``; Ukrainian
only), with ``--methods`` or ``--config configs/baselines/readable.yaml``:

- ``readable``: the base alone, without the neural model.
- ``readable_neural``, ``readable_gated``: the neural model corrects every
  decision, or only those the base is unsure about.

``authorship explain`` shows what these decisions rest on.

``char_svm_masked`` (Ukrainian only, ``--config configs/baselines/masked.yaml``)
is the char SVM on texts without the stems of their content words.

``--features`` / ``--exclude-features`` with ``--tag`` run the methods that
read StyloMetrix features on a subset of them, as in ``experiment.py``, into
``results/feature_sets/<tag>/baselines/``.

Hyperparameters are fixed, common defaults; nothing is tuned on test data
(``authorship/models.py``). Output: ``results/baselines/<method>/`` with
``all_results[_cross_book].csv`` and ``predictions[_cross_book].csv`` in the
format of ``experiment.py``, a ``run_<mode>.json`` record, and
``results/baselines/accuracy_by_method.png`` (with the Random Forest from
``results/``). With ``--normalize`` the methods see the normalized chunk
texts and features, and everything goes to ``results/normalized/baselines/``
(Random Forest from ``results/normalized/``).
"""

from __future__ import annotations

import argparse

from authorship import config, logs, run_record
from authorship.extractors.registry import EXTRACTORS
from authorship.models import BASELINES, FUSIONS, HYBRIDS, MASKED, READABLES
from authorship.runs import baselines
from authorship.selection import selection


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["en", "uk"], help="run one language only")
    p.add_argument("--lengths", type=int, nargs="+", help="override the length grid")
    p.add_argument("--mode", choices=["within_book", "cross_book", "both"],
                   help="split(s) to evaluate on (default: both)")
    p.add_argument("--methods", nargs="+", choices=[*BASELINES, *FUSIONS, *HYBRIDS, *READABLES, *MASKED],
                   help="methods to run (default: the four baselines, without fusion, hybrid, readable and masked)")
    config.add_extractor_argument(p)
    config.add_selection_arguments(p, "results/feature_sets/<tag>/baselines/")
    p.add_argument("--normalize", action=argparse.BooleanOptionalAction,
                   help="normalized chunk texts and features (run experiment.py --normalize first); "
                   "output in results/normalized/baselines/")
    config.add_parse_argument(p)
    config.add_mlflow_argument(p)
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    p = build_parser(prog)
    args, config_record = config.parse_args(p, config.BaselinesConfig, argv)
    langs = ["en", "uk"] if args.only is None else [args.only]
    specs = [EXTRACTORS[args.extractor].spec(lang, args.parse, args.normalize) for lang in langs]
    try:
        selected = selection(specs, args.features, args.exclude_features)
    except ValueError as exc:
        p.error(str(exc))
    record = run_record.start("baselines.py", argv) | {"config": config_record}
    return baselines.run(args, specs, selected, record)

