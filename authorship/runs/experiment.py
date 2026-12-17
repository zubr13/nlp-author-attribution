"""The Random Forest on StyloMetrix features over the length grid (``experiment.py``)."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from authorship import cache, paths, tracking
from authorship.corpus import CORPORA, Corpus
from authorship.corpus.manifest import corpus_state
from authorship.evaluation import evaluate, nan_report
from authorship.extractors.stylometrix import StyloMetrixExtractor, StyloMetrixSpec
from authorship.models import classifier_settings
from authorship.runs import common
from authorship.seed import seed_everything
from authorship.selection import select_features
from authorship.splits import Mode, clear_caches, split_params

log = logging.getLogger(__name__)


def run_language(
    mode: str,
    spec: StyloMetrixSpec,
    corpus: Corpus,
    lengths: list[int],
    corpus_version: str,
    feature_codes: list[str] | None = None,
    normalize: bool = False,
    workers: int = 1,
    device: str = "cpu",
) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    """Score rows, a :func:`nan_report` per length, and per-chunk predictions;
    ``feature_codes`` limits the cached features passed to the classifier
    (all of them if None). With ``normalize`` the features come from the
    normalized chunk texts (``spec`` must be built with the same flag),
    while splits and predictions still identify each chunk by the hash of
    its raw text, so raw and normalized runs pair up. Missing vectors of all
    lengths are extracted first, by ``workers`` processes on ``device`` (see
    :func:`authorship.cache.fill`)."""
    lang = spec.lang
    bpa = corpus.books()
    min_books = min(len(bpa[a]) for a in bpa) if bpa else 0
    if mode == "cross_book" and min_books < 1:
        raise RuntimeError(
            f"{lang}: cross_book needs at least one .txt per author; got {bpa!r}"
        )
    if mode == "cross_book" and min_books < 2:
        log.warning(
            "%s: cross_book works best with ≥2 books/author; min is %d",
            lang,
            min_books,
        )

    samples = {length: common.chunks(corpus, length, normalize) for length in lengths}
    cache.fill(
        StyloMetrixExtractor(spec, device), [s for _, inputs in samples.values() for s in inputs], workers
    )

    rows: list[dict] = []
    quality: list[dict] = []
    predictions: list[dict] = []
    for length in lengths:
        log.info("=== %s  mode=%s  length=%d ===", lang.upper(), mode, length)
        if not samples[length][0]:
            log.warning("no samples at length %d, skipping", length)
            continue
        data = common.length_data(corpus, mode, length, spec, corpus_version, samples=samples[length])
        df = data.features if feature_codes is None else select_features(data.features, feature_codes)
        quality.append({"length": length} | nan_report(df))

        base = {"mode": mode, "language": lang, "length": length}
        scores, preds = evaluate(df, data.split)
        rows += [base | s for s in scores]
        predictions += [base | p for p in preds]
    clear_caches()
    return pd.DataFrame(rows), quality, pd.DataFrame(predictions)


def settings(lengths: list[int], normalize: bool = False) -> dict:
    return common.settings(lengths, normalize) | {"classifier": classifier_settings()}


def run(
    args: argparse.Namespace, specs: list[StyloMetrixSpec], selected: dict[str, list[str] | None], record: dict
) -> int:
    """Every mode of ``args.mode``: CSVs, predictions and a run record per mode."""
    out_dir = (
        paths.FEATURE_SETS_DIR / args.tag if args.tag else paths.NORMALIZED_DIR if args.normalize else paths.RESULTS_DIR
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_set = None
    if args.tag:
        feature_set = {
            "tag": args.tag,
            "include": args.features,
            "exclude": args.exclude_features,
            "normalize": args.normalize,
            "features": {
                spec.lang: selected[spec.lang] or spec.feature_codes for spec in specs
            },
        }
        (out_dir / "feature_set.json").write_text(
            json.dumps(feature_set, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        log.info(
            "feature set %r: %s",
            args.tag,
            ", ".join(f"{lang} {len(c)} features" for lang, c in feature_set["features"].items()),
        )

    paths.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything()

    modes: list[Mode] = (
        [args.mode] if args.mode in ("within_book", "cross_book") else ["within_book", "cross_book"]
    )
    corpus = corpus_state()
    record |= {
        "corpus": corpus,
        "extractors": {spec.lang: spec.record() for spec in specs},
        "feature_set": feature_set,
        "settings": settings(args.lengths, args.normalize),
        "extraction": {"workers": args.workers, "device": args.device},
    }

    for m in modes:
        suffix = "" if m == "within_book" else f"_{m}"
        all_frames: list[pd.DataFrame] = []
        all_predictions: list[pd.DataFrame] = []
        outputs: list[str] = []
        data_quality: dict[str, list[dict]] = {}
        for spec in specs:
            lang_corpus = CORPORA[spec.lang]
            df, data_quality[spec.lang], preds = run_language(
                m, spec, lang_corpus, args.lengths, corpus["corpus_version"], selected[spec.lang],
                args.normalize, args.workers, args.device,
            )
            df.to_csv(out_dir / f"{lang_corpus.name}{suffix}.csv", index=False)
            outputs.append(f"{lang_corpus.name}{suffix}.csv")
            all_frames.append(df)
            all_predictions.append(preds)
        merged = pd.concat(all_frames, ignore_index=True)
        out_csv = f"all_results{suffix}.csv"
        merged.to_csv(out_dir / out_csv, index=False)
        pred_csv = f"predictions{suffix}.csv"
        pd.concat(all_predictions, ignore_index=True).to_csv(out_dir / pred_csv, index=False)
        outputs += [out_csv, pred_csv]
        tracking.save_record(
            out_dir / f"run_{m}.json",
            record
            | {
                "mode": m,
                "split_params": split_params(m),
                "outputs": outputs,
                "data_quality": data_quality,
            },
            args.mlflow,
        )
        n_dropped = sum(q["n_nan_dropped"] for qs in data_quality.values() for q in qs)
        log.info("wrote %s and run_%s.json (%d rows dropped for NaN)", out_dir / out_csv, m, n_dropped)
    return 0
