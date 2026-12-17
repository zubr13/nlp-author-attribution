"""The baselines on the chunks and saved splits of the Random Forest (``baselines.py``)."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from authorship import paths, tracking
from authorship.corpus import CORPORA
from authorship.corpus.manifest import corpus_state
from authorship.evaluation import evaluate, model_inputs, nan_report
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.stylometrix import stylometrix_spec
from authorship.models import FUSION_BLOCKS, FUSIONS, METHODS, model_settings
from authorship.plotting import plot_methods
from authorship.runs import common
from authorship.seed import seed_everything
from authorship.splits import clear_caches, split_params

log = logging.getLogger(__name__)


def run_length(
    mode: str,
    lang: str,
    length: int,
    spec: ExtractorSpec,
    corpus_version: str,
    methods: list[str],
    normalize: bool = False,
) -> tuple[dict[str, tuple[list[dict], list[dict]]], dict]:
    """Scores and predictions of every method at one length, and the NaN report."""
    data = common.length_data(CORPORA[lang], mode, length, spec, corpus_version, normalize)
    texts = np.array([s.text for s in data.inputs], dtype=object)
    base = {"mode": mode, "language": lang, "length": length}
    out = {}
    for name in methods:
        method = METHODS[name]
        log.info("=== %s  mode=%s  length=%d  %s ===", lang.upper(), mode, length, name)
        inputs = model_inputs(method.input, data.features, texts)
        scores, preds = evaluate(data.features, data.split, method.make, inputs)
        out[name] = ([base | s for s in scores], [base | p for p in preds])
    return out, {"length": length} | nan_report(data.features)


def run(args: argparse.Namespace, record: dict) -> int:
    """Every method and mode: CSVs, predictions and a run record in ``results/[normalized/]baselines/<method>/``."""
    rf_dir = paths.NORMALIZED_DIR if args.normalize else paths.RESULTS_DIR
    out_root = rf_dir / "baselines"

    langs = ["en", "uk"] if args.only is None else [args.only]
    modes = ["within_book", "cross_book"] if args.mode == "both" else [args.mode]
    seed_everything()

    corpus = corpus_state()
    specs = {lang: stylometrix_spec(lang, args.parse, args.normalize) for lang in langs}
    record |= {
        "corpus": corpus,
        "extractors": {lang: spec.record() for lang, spec in specs.items()},
    }

    for mode in modes:
        suffix = "" if mode == "within_book" else "_cross_book"
        scores: dict[str, list[dict]] = {m: [] for m in args.methods}
        predictions: dict[str, list[dict]] = {m: [] for m in args.methods}
        quality: dict[str, list[dict]] = {}
        for lang in langs:
            quality[lang] = []
            for length in args.lengths:
                per_method, q = run_length(
                    mode, lang, length, specs[lang], corpus["corpus_version"], args.methods, args.normalize
                )
                quality[lang].append(q)
                for m, (s, pr) in per_method.items():
                    scores[m] += s
                    predictions[m] += pr
            clear_caches()

        for m in args.methods:
            out_dir = out_root / m
            out_dir.mkdir(parents=True, exist_ok=True)
            outputs = [f"all_results{suffix}.csv", f"predictions{suffix}.csv"]
            pd.DataFrame(scores[m]).to_csv(out_dir / outputs[0], index=False)
            pd.DataFrame(predictions[m]).to_csv(out_dir / outputs[1], index=False)
            method = METHODS[m]
            tracking.save_record(
                out_dir / f"run_{mode}.json",
                record
                | {
                    "method": m,
                    "mode": mode,
                    "settings": common.settings(args.lengths, args.normalize)
                    | {"input": method.input, "model": model_settings(method.make())},
                    "split_params": split_params(mode),
                    "outputs": outputs,
                    "data_quality": quality,
                },
                args.mlflow,
            )
            means = pd.DataFrame(scores[m]).groupby("language")["accuracy"].mean()
            log.info("%s %s: mean accuracy over lengths %s", m, mode, means.round(3).to_dict())

    plot_methods(rf_dir, out_root, out_root / "accuracy_by_method.png")
    if any((out_root / m).is_dir() for m in FUSIONS):
        blocks = tuple(name for name, _, _ in FUSION_BLOCKS)
        plot_methods(None, out_root, out_root / "accuracy_fusion.png", blocks + FUSIONS)
    log.info("wrote %s", out_root.relative_to(paths.ROOT))
    return 0
