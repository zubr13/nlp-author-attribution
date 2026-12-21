"""Run the text-length authorship-attribution experiment.

``within_book``: stratified K-fold on chunk labels (book-level info ignored).

``cross_book``: in each of R rounds, hold out the r-th book of every
author, train on all other chunks, test on held-out books. R is the
minimum, across authors, of the number of ``*.txt`` book files, so
everyone contributes one unseen book to the test set each round.

1. For each (language, L): split each ``*.txt`` into non-overlapping
   windows of L tokens; cap per author at ``MAX_SAMPLES_PER_AUTHOR`` with a
   deterministic subsample; tag each window with the book stem
   (filename without ``.txt``). With ``--normalize`` the same windows are
   normalized (``textnorm.py``) before feature extraction, and results go to
   ``results/normalized/``.
2. StyloMetrix features, cached per chunk by text hash and extractor version
   (``results/features/<lang>/<extractor>-<version_id>/``), shared by all
   lengths and modes. By default (``--parse book``) each book is parsed once
   in segments (cached in ``results/parses/``) and every chunk is cut out of
   that parse; ``--parse chunk`` parses every chunk on its own.
3. Train/test assignment per (language, mode, length), saved to
   ``results/splits/<lang>/<mode>_<L>.json`` with the ``corpus_version`` and
   reused while the corpus and samples are unchanged. In ``cross_book``, test
   chunks whose text also occurs in a training book of the same author are
   excluded (the Vynnychenko volumes reprint some stories).
4. Random Forest on those splits, using all cached features or the subset
   chosen with ``--features`` / ``--exclude-features`` (StyloMetrix group
   names or feature codes). A subset needs ``--tag`` and is written to
   ``results/feature_sets/<tag>/`` with a ``feature_set.json``.
5. Write CSV: ``mode, language, length, fold, round, accuracy, macro_f1,
   n_test, n_excluded`` (``round`` empty for within, ``fold`` empty for
   cross), ``predictions[_cross_book].csv`` with the predicted author of
   every test chunk (input of ``stats.py``), and a ``run_<mode>.json`` record
   (git commit, corpus version, extractor versions, packages, settings, rows
   dropped for NaN features).

The steps are the modules of the ``authorship`` package; this script parses
the command line and calls ``authorship.runs.experiment``.
"""

from __future__ import annotations

import argparse

from authorship import config, logs, run_record
from authorship.extractors.stylometrix import stylometrix_spec
from authorship.runs import experiment
from authorship.selection import feature_listing, resolve_feature_selection


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument(
        "--only", choices=["en", "uk"], help="run one language only"
    )
    p.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        help="override the length grid",
    )
    p.add_argument(
        "--mode",
        choices=["within_book", "cross_book", "both"],
        help="within: stratified 5-fold on chunks; cross: holdout book rounds; both: two passes (slow). Default: within_book",
    )
    p.add_argument(
        "--features",
        nargs="+",
        metavar="NAME",
        help="use only these StyloMetrix groups (e.g. Lexical Grammar) or feature codes",
    )
    p.add_argument(
        "--exclude-features",
        nargs="+",
        metavar="NAME",
        help="drop these StyloMetrix groups or feature codes",
    )
    p.add_argument(
        "--tag",
        help="name of the feature set; results go to results/feature_sets/<tag>/ "
        "(required with --features / --exclude-features)",
    )
    p.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        help="features from normalized chunk texts (textnorm.py); results go to "
        "results/normalized/ unless --tag is given",
    )
    p.add_argument(
        "--workers",
        type=int,
        help="processes extracting missing StyloMetrix vectors in parallel (default 2; "
        "each loads its own spaCy model, up to about 3 GB on the CPU)",
    )
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        help="where spaCy runs: auto uses the GPU (CUDA or Apple MPS) when available; "
        "features are identical on both (default auto)",
    )
    config.add_parse_argument(p)
    config.add_mlflow_argument(p)
    p.add_argument(
        "--list-features",
        action="store_true",
        help="print the feature groups and codes of each language and exit",
    )
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    p = build_parser(prog)
    args, config_record = config.parse_args(p, config.ExperimentConfig, argv)
    langs = ["en", "uk"] if args.only is None else [args.only]

    specs = [stylometrix_spec(lang, args.parse, args.normalize) for lang in langs]
    if args.list_features:
        print(feature_listing(specs))
        return 0
    selected: dict[str, list[str] | None] = {spec.lang: None for spec in specs}
    if args.features or args.exclude_features:
        try:
            selected |= resolve_feature_selection(specs, tuple(args.features), tuple(args.exclude_features))
        except ValueError as exc:
            p.error(str(exc))

    record = run_record.start("experiment.py", argv) | {"config": config_record}
    return experiment.run(args, specs, selected, record)

