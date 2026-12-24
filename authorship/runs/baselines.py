"""Every other method on the chunks and saved splits of the Random Forest (``baselines.py``).

Only reads the feature cache; the loop is :mod:`authorship.runs.classification`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from authorship import paths
from authorship.corpus.manifest import corpus_state
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.registry import DEFAULT_EXTRACTOR
from authorship.models import BASELINES, FUSION_BLOCKS, FUSIONS, HYBRIDS, METHODS, READABLES
from authorship.plotting import plot_methods
from authorship.runs import classification, common
from authorship.seed import seed_everything

log = logging.getLogger(__name__)


def run(
    args: argparse.Namespace, specs: list[ExtractorSpec], selected: classification.Selection, record: dict
) -> int:
    """Every method and mode, in ``baselines/<method>/`` of the Random Forest's folder, and the figures."""
    rf_dir = classification.results_dir(args)
    out_root = rf_dir / "baselines"
    seed_everything()
    classification.check_books(specs, classification.modes(args))
    record |= {
        "corpus": corpus_state(),
        "extractors": {spec.lang: spec.record() for spec in specs},
        "feature_set": classification.write_feature_set(args, specs, selected, out_root),
        "settings": common.settings(args.lengths, args.normalize),
    }
    classification.run(args, args.methods, specs, selected, record, lambda method: out_root / method)

    if args.extractor != DEFAULT_EXTRACTOR:  # the figures' labels name StyloMetrix
        return 0
    def folders(methods: tuple[str, ...]) -> dict[str, Path]:
        return {METHODS[m].label: out_root / m for m in methods}

    blocks = folders(tuple(name for name, _, _ in FUSION_BLOCKS))
    plot_methods({METHODS["random_forest"].label: rf_dir} | folders(BASELINES), out_root / "accuracy_by_method.png")
    if any((out_root / m).is_dir() for m in FUSIONS):
        plot_methods(blocks | folders(FUSIONS), out_root / "accuracy_fusion.png")
    if any((out_root / m).is_dir() for m in HYBRIDS):
        neural = {"Логістична регресія (Modern-LiBERTa)": paths.RESULTS_DIR / "neural" / "baselines" / "logreg"}
        plot_methods(blocks | neural | folders(HYBRIDS), out_root / "accuracy_hybrid.png", "uk")
    if any((out_root / m).is_dir() for m in READABLES):
        plot_methods(blocks | folders(("hybrid_weighted", *READABLES)), out_root / "accuracy_readable.png", "uk")
    log.info("wrote %s", paths.shown(out_root))
    return 0
