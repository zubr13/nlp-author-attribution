"""Feature-group importance per language and length (``feature_importance.py``)."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from authorship import paths, tracking
from authorship.corpus import CORPORA
from authorship.corpus.manifest import corpus_state
from authorship.evaluation import nan_report
from authorship.extractors.stylometrix import stylometrix_spec
from authorship.interpretation import CURVE_KS, N_PERMUTATIONS, analyse
from authorship.plotting import plot_curve, plot_groups
from authorship.runs import common, experiment
from authorship.splits import clear_caches, split_params

log = logging.getLogger(__name__)


def run(args: argparse.Namespace, record: dict) -> int:
    """Group, feature and curve CSVs, two plots and a run record per language in ``results/importance/<mode>/``."""
    out_dir = paths.IMPORTANCE_DIR / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = corpus_state()
    record["corpus"] = corpus
    for lang in ["en", "uk"] if args.only is None else [args.only]:
        spec = stylometrix_spec(lang, args.parse)
        group_rows: list[dict] = []
        feature_rows: list[dict] = []
        curve_rows: list[dict] = []
        quality: list[dict] = []
        for length in args.lengths:
            data = common.length_data(CORPORA[lang], args.mode, length, spec, corpus["corpus_version"])
            quality.append({"length": length} | nan_report(data.features))
            g, f, c = analyse(data.features, data.split, spec, length)
            group_rows += g
            feature_rows += f
            curve_rows += c
        clear_caches()

        groups, features, curve = (pd.DataFrame(r) for r in (group_rows, feature_rows, curve_rows))
        outputs = {
            "group_importance": f"group_importance_{lang}.csv",
            "feature_importance": f"feature_importance_{lang}.csv",
            "add_features_curve": f"add_features_curve_{lang}.csv",
        }
        groups.to_csv(out_dir / outputs["group_importance"], index=False)
        features.to_csv(out_dir / outputs["feature_importance"], index=False)
        curve.to_csv(out_dir / outputs["add_features_curve"], index=False)
        plot_groups(groups, lang, args.mode, out_dir / f"group_importance_{lang}.png")
        plot_curve(curve, lang, args.mode, out_dir / f"add_features_{lang}.png")
        tracking.save_record(
            out_dir / f"run_{lang}.json",
            record
            | {
                "language": lang,
                "mode": args.mode,
                "extractors": {lang: spec.record()},
                "settings": experiment.settings(args.lengths)
                | {"n_permutations": N_PERMUTATIONS, "curve_ks": list(CURVE_KS)},
                "split_params": split_params(args.mode),
                "outputs": list(outputs.values()),
                "data_quality": {lang: quality},
            },
            args.mlflow,
        )

        summary = groups.groupby("group")[["permutation_drop", "only_accuracy", "without_accuracy"]].mean()
        log.info("%s: group means over lengths\n%s", lang, summary.round(3).to_string())
        top = features.groupby("feature")["impurity_importance"].mean().nlargest(10)
        log.info("%s: top features by mean impurity importance\n%s", lang, top.round(4).to_string())
    log.info("wrote %s", out_dir.relative_to(paths.ROOT))
    return 0
