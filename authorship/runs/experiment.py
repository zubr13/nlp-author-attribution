"""The Random Forest on the features of one extractor over the length grid (``experiment.py``).

Extracts the features that are missing from the cache, then runs
:mod:`authorship.runs.classification`.
"""

from __future__ import annotations

import argparse

from authorship import cache
from authorship.corpus import CORPORA
from authorship.corpus.manifest import corpus_state
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.registry import EXTRACTORS
from authorship.models import classifier_settings
from authorship.runs import classification, common
from authorship.seed import seed_everything

METHOD = "random_forest"


def settings(lengths: list[int], normalize: bool = False) -> dict:
    return common.settings(lengths, normalize) | {"classifier": classifier_settings()}


def extract(args: argparse.Namespace, specs: list[ExtractorSpec]) -> None:
    """Missing vectors of all lengths, by ``args.workers`` processes (see :func:`authorship.cache.fill`)."""
    for spec in specs:
        samples = [
            s for length in args.lengths for s in common.chunks(CORPORA[spec.lang], length, args.normalize)[1]
        ]
        cache.fill(EXTRACTORS[args.extractor].make(spec, args.device), samples, args.workers)


def run(
    args: argparse.Namespace, specs: list[ExtractorSpec], selected: classification.Selection, record: dict
) -> int:
    """Every mode of ``args.mode``, in the results folder of the options."""
    out_dir = classification.results_dir(args)
    seed_everything()
    classification.check_books(specs, classification.modes(args))
    record |= {
        "corpus": corpus_state(),
        "extractors": {spec.lang: spec.record() for spec in specs},
        "feature_set": classification.write_feature_set(args, specs, selected, out_dir),
        "settings": settings(args.lengths, args.normalize),
        "extraction": {
            "workers": args.workers, "device": args.device, "worker_threads": cache.worker_threads(args.workers),
        },
    }
    extract(args, specs)
    classification.run(args, [METHOD], specs, selected, record, lambda _: out_dir, per_language=True)
    return 0
