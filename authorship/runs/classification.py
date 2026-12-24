"""The one classification pipeline: language × mode × length × method.

``experiment.py`` runs it for the Random Forest, ``baselines.py`` for every
other method of :data:`authorship.models.METHODS`. Both get the same saved
splits, feature selection, CSVs and run records from here.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from authorship import paths, tracking
from authorship.corpus import CORPORA, Corpus
from authorship.evaluation import evaluate, model_inputs, nan_report
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.registry import DEFAULT_EXTRACTOR
from authorship.models import METHODS, model_settings
from authorship.runs import common
from authorship.selection import select_features
from authorship.splits import Mode, clear_caches, split_params

log = logging.getLogger(__name__)

# Kept feature codes per language; None keeps all of them.
Selection = dict[str, list[str] | None]


@dataclass
class Results:
    """What one method produced, over languages and lengths."""

    scores: list[dict] = field(default_factory=list)
    predictions: list[dict] = field(default_factory=list)


def modes(args: argparse.Namespace) -> list[Mode]:
    return ["within_book", "cross_book"] if args.mode == "both" else [args.mode]


def results_dir(args: argparse.Namespace) -> Path:
    """The Random Forest's folder for these options; the other methods write to ``baselines/`` in it."""
    if args.tag:
        return paths.FEATURE_SETS_DIR / args.tag
    if args.extractor != DEFAULT_EXTRACTOR:
        return paths.RESULTS_DIR / args.extractor / ("normalized" if args.normalize else "")
    return paths.NORMALIZED_DIR if args.normalize else paths.RESULTS_DIR


def check_books(specs: Sequence[ExtractorSpec], run_modes: Sequence[Mode]) -> None:
    """Fail before any work if cross_book has no book to hold out."""
    if "cross_book" not in run_modes:
        return
    for spec in specs:
        books = CORPORA[spec.lang].books()
        fewest = min((len(b) for b in books.values()), default=0)
        if fewest < 1:
            raise RuntimeError(f"{spec.lang}: cross_book needs at least one .txt per author; got {books!r}")
        if fewest < 2:
            log.warning("%s: cross_book works best with ≥2 books/author; min is %d", spec.lang, fewest)


def write_feature_set(
    args: argparse.Namespace, specs: Sequence[ExtractorSpec], selected: Selection, out_dir: Path
) -> dict | None:
    """``feature_set.json`` of a tagged run, also the ``feature_set`` of its run records."""
    if not args.tag:
        return None
    feature_set = {
        "tag": args.tag,
        "include": args.features,
        "exclude": args.exclude_features,
        "normalize": args.normalize,
        "features": {spec.lang: selected[spec.lang] or spec.feature_codes for spec in specs},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "feature_set.json").write_text(
        json.dumps(feature_set, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log.info(
        "feature set %r: %s",
        args.tag,
        ", ".join(f"{lang} {len(c)} features" for lang, c in feature_set["features"].items()),
    )
    return feature_set


def run_language(
    mode: Mode,
    spec: ExtractorSpec,
    corpus: Corpus,
    lengths: Sequence[int],
    corpus_version: str,
    methods: Sequence[str],
    feature_codes: list[str] | None = None,
    normalize: bool = False,
    extra: dict[str, ExtractorSpec] | None = None,
) -> tuple[dict[str, Results], list[dict]]:
    """Results of every method, and a :func:`nan_report` per length.

    ``feature_codes`` limits the cached features the methods see (all if
    None). With ``normalize`` features and texts come from the normalized
    chunks (``spec`` must be built with the same flag), while splits and
    predictions still identify each chunk by the hash of its raw text, so raw
    and normalized runs pair up. ``extra`` holds the specs of the other
    extractors the methods read (:func:`authorship.runs.common.extra_specs`).
    """
    results = {name: Results() for name in methods}
    quality: list[dict] = []
    for length in lengths:
        samples = common.chunks(corpus, length, normalize)
        if not samples[0]:
            log.warning("%s: no samples at length %d, skipping", spec.lang, length)
            continue
        data = common.length_data(corpus, mode, length, spec, corpus_version, samples=samples)
        features = data.features if feature_codes is None else select_features(data.features, feature_codes)
        texts = np.array([s.text for s in data.inputs], dtype=object)
        vectors = common.extra_inputs(extra or {}, data.inputs)
        quality.append({"length": length} | nan_report(features))
        base = {"mode": mode, "language": spec.lang, "length": length}
        for name in methods:
            method = METHODS[name]
            log.info("=== %s  mode=%s  length=%d  %s ===", spec.lang.upper(), mode, length, name)
            scores, predictions = evaluate(
                features, data.split, method.make,
                model_inputs(method.input, features, texts, {e: vectors[e] for e in method.extractors}),
            )
            results[name].scores += [base | s for s in scores]
            results[name].predictions += [base | p for p in predictions]
    clear_caches()
    return results, quality


def run(
    args: argparse.Namespace,
    methods: Sequence[str],
    specs: Sequence[ExtractorSpec],
    selected: Selection,
    record: dict,
    out_dir: Callable[[str], Path],
    per_language: bool = False,
) -> None:
    """Every mode of ``args.mode``: CSVs, predictions and a run record per method in ``out_dir(method)``.

    ``record`` holds what all records of the run share, ``corpus`` included;
    its ``settings`` are extended with the method's. ``per_language`` also
    writes the scores of each language to a file of its own.
    """
    extra = {spec.lang: common.extra_specs(methods, spec.lang, args.parse, args.normalize) for spec in specs}
    for mode in modes(args):
        suffix = "" if mode == "within_book" else f"_{mode}"
        results = {name: Results() for name in methods}
        quality: dict[str, list[dict]] = {}
        for spec in specs:
            by_method, quality[spec.lang] = run_language(
                mode, spec, CORPORA[spec.lang], args.lengths, record["corpus"]["corpus_version"], methods,
                selected[spec.lang], args.normalize, extra[spec.lang],
            )
            for name, r in by_method.items():
                results[name].scores += r.scores
                results[name].predictions += r.predictions

        for name in methods:
            folder = out_dir(name)
            folder.mkdir(parents=True, exist_ok=True)
            scores = pd.DataFrame(results[name].scores)
            tables = {}
            if per_language:
                tables = {
                    f"{CORPORA[spec.lang].name}{suffix}.csv": scores[scores["language"] == spec.lang] for spec in specs
                }
            tables |= {
                f"all_results{suffix}.csv": scores,
                f"predictions{suffix}.csv": pd.DataFrame(results[name].predictions),
            }
            for file_name, table in tables.items():
                table.to_csv(folder / file_name, index=False)
            method = METHODS[name]
            read = {
                e: {lang: by_name[e].record() for lang, by_name in extra.items()} for e in method.extractors
            }
            tracking.save_record(
                folder / f"run_{mode}.json",
                record
                | {
                    "method": name,
                    "mode": mode,
                    "settings": record["settings"] | {"input": method.input, "model": model_settings(method.make())},
                    "split_params": split_params(mode),
                    "outputs": list(tables),
                    "data_quality": quality,
                }
                | ({"extra_extractors": read} if read else {}),
                args.mlflow,
            )
            means = scores.groupby("language")["accuracy"].mean().round(3).to_dict()
            log.info("%s %s: mean accuracy over lengths %s; wrote %s", name, mode, means, paths.shown(folder))
        n_dropped = sum(q["n_nan_dropped"] for qs in quality.values() for q in qs)
        log.info("%s: %d rows dropped for NaN", mode, n_dropped)
