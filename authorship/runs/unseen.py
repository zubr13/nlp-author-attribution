"""The methods on texts the neural model cannot have read, next to texts it has read (``authorship unseen``).

``collect`` builds the two sets of texts (:mod:`authorship.corpus.columns`).
``run`` tests every method within each of them, on folds of whole texts, and
asks whether the neural model's margin over the methods without pre-training
shrinks on the unseen texts.
"""

from __future__ import annotations

import argparse
import logging
from urllib.parse import unquote

import numpy as np
import pandas as pd

from authorship import cache, paths, tracking
from authorship.config import UnseenConfig
from authorship.corpus import columns, kobza
from authorship.corpus.manifest import load_manifest
from authorship.evaluation import evaluate, model_inputs
from authorship.extractors.registry import EXTRACTORS
from authorship.models import METHODS, model_settings
from authorship.preprocessing.chunks import Sample, build_samples, text_key
from authorship.runs import common
from authorship.seed import RANDOM_SEED, seed_everything, stable_seed
from authorship.stats import N_BOOT, margins, period_summary

FOLDS = 5
LANG = "uk"
# label: the method, and the extractor whose vectors are its features
STREAMS = {
    "char_svm": ("char_svm", "stylometrix"),
    "stylometrix": ("logreg", "stylometrix"),
    "neural": ("logreg", "neural"),
    "hybrid_weighted": ("hybrid_weighted", "stylometrix"),
    "hybrid_char_neural": ("hybrid_char_neural", "stylometrix"),
}
# (a, b): the margin of b over a, in each period
MARGINS = (("char_svm", "neural"), ("stylometrix", "neural"), ("char_svm", "hybrid_weighted"))

log = logging.getLogger(__name__)


def collect(config: UnseenConfig) -> None:
    """The texts of both periods in ``columns_dataset/`` and their manifest."""
    raw = paths.COLUMNS_DIR / "raw"
    hosts: list[str] = sorted({a.site for a in config.authors.values()})
    known = kobza.pages(hosts, raw / "kobza" / "_".join(hosts))
    after, until, since = (d.isoformat() for d in (config.published_after, config.read_until, config.read_since))
    entries = []
    authors = {}
    for key, given in config.authors.items():
        who = authors[key] = columns.Author(given.name, given.site, given.archive)
        most = max(s.chunks_per_author for s in config.sets.values() if key in s.authors)

        def enough(pages: list[columns.Page], most: int = most) -> bool:
            chosen = columns.select(pages, known, after, until, most)
            n_unseen = sum(p.published > after for p in pages)
            return len(chosen["read"]) >= min(most, n_unseen) and min(p.published for p in pages) <= until

        pages = columns.archive(key, who, since, enough, raw)
        saved = []
        for period, chosen in columns.select(pages, known, after, until, most).items():
            log.info("%s, %s: %d texts", key, period, len(chosen))
            texts = (columns.save(period, who, p, known.get(kobza.key(p.url)), raw, paths.COLUMNS_DIR) for p in chosen)
            saved.append([entry for entry in texts if entry])
        n = min(map(len, saved))  # cleaning leaves some texts out, and the oldest of the other period go with them
        entries += [entry for part in saved for entry in part[:n]]
    columns.remove_others(entries, paths.COLUMNS_DIR)
    manifest = columns.write_manifest(entries, authors)
    log.info("%d texts, corpus version %s", len(entries), manifest["corpus_version"])


def book_pages() -> pd.DataFrame:
    """How many Wikisource pages of each Ukrainian book the training corpus lists (``books_in_corpus.csv``)."""
    host = "uk.wikisource.org"
    known = [unquote(k).removeprefix(f"{host}/wiki/").replace("_", " ")
             for k in kobza.pages([host], paths.COLUMNS_DIR / "raw" / "kobza" / host)]
    rows = [
        {"author": b["author"], "book": b["book"], "edition": b["edition"],
         "pages_in_corpus": sum(t == b["edition"] or t.startswith(b["edition"] + "/") for t in known)}
        for b in load_manifest()["books"] if b["lang"] == LANG
    ]
    table = pd.DataFrame(rows)
    paths.UNSEEN_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.UNSEEN_DIR / "books_in_corpus.csv", index=False)
    log.info("%d of %d books have a Wikisource page in the training corpus", (table["pages_in_corpus"] > 0).sum(), len(table))
    return table


def text_folds(samples: list[Sample], corpus_version: str) -> dict:
    """A ``cross_book`` split in which each of ``FOLDS`` rounds holds out a fifth of every author's texts."""
    round_of: dict[tuple[str, str], int] = {}
    for author in sorted({s.author for s in samples}):
        texts = sorted({s.book for s in samples if s.author == author})
        rng = np.random.default_rng(stable_seed("text_folds", author, RANDOM_SEED))
        round_of |= {(author, t): i % FOLDS for i, t in enumerate(rng.permutation(texts))}
    return {
        "lang": LANG,
        "mode": "cross_book",
        "corpus_version": corpus_version,
        "rounds": [{"round": r} for r in range(FOLDS)],
        "chunks": [
            {"text_sha256": text_key(s.text), "author": s.author, "book": s.book,
             "test_round": round_of[s.author, s.book], "excluded": False}
            for s in samples
        ],
    }


def _samples(config: UnseenConfig, group: str, period: str, length: int) -> list[Sample]:
    chosen = config.sets[group]
    return build_samples(paths.COLUMNS_DIR / period, frozenset(chosen.authors), length, cap=chosen.chunks_per_author)


def _predict(samples: list[Sample], version: str) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict]:
    """Scores and predictions of every stream on one set of chunks, all on the same test chunks."""
    specs = {name: EXTRACTORS[name].spec(LANG, "book", False) for name in ("stylometrix", "neural")}
    features = cache.cached_features(specs["stylometrix"], samples)
    texts = np.array([s.text for s in samples], dtype=object)
    vectors = common.extra_inputs({"neural": specs["neural"]}, samples)
    split = text_folds(samples, version)
    scores, predictions = {}, {}
    for label, (name, extractor) in STREAMS.items():
        method = METHODS[name]
        inputs = vectors["neural"] if extractor == "neural" else model_inputs(method.input, features, texts, vectors)
        scores[label], predictions[label] = evaluate(features, split, method.make, inputs)
    return scores, predictions, {label: spec.record() for label, spec in specs.items()}


def run(config: UnseenConfig, args: argparse.Namespace, record: dict) -> int:
    """Per set of authors: ``predictions.csv``, ``summary.csv`` and ``margins.csv`` in ``results/unseen/<set>/``."""
    seed_everything()
    manifest = columns.load_manifest()
    columns.check_texts(manifest, paths.COLUMNS_DIR)
    grid = [(g, p, n) for g in config.sets for p in columns.PERIODS for n in config.lengths]
    wanted = {key: _samples(config, *key) for key in grid}
    for name in ("stylometrix", "neural"):
        extractor = EXTRACTORS[name]
        cache.fill(extractor.make(extractor.spec(LANG, "book", False), args.device),
                   [s for samples in wanted.values() for s in samples], args.workers)

    for group in config.sets:
        rows: list[dict] = []
        scores: list[dict] = []
        extractors: dict = {}
        for period in columns.PERIODS:
            for length in config.lengths:
                log.info("=== %s, %s texts, length %d ===", group, period, length)
                found, predicted, extractors = _predict(wanted[group, period, length], manifest["corpus_version"])
                base = {"period": period, "length": length}
                scores += [base | {"method": m} | s for m, part in found.items() for s in part]
                first = predicted[next(iter(STREAMS))]
                rows += [
                    base | {k: row[k] for k in ("round", "text_sha256", "book", "author")}
                    | {f"pred_{m}": predicted[m][i]["predicted"] for m in STREAMS}
                    for i, row in enumerate(first)
                ]
        out = paths.UNSEEN_DIR / group
        out.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows)
        tables = {
            "scores.csv": pd.DataFrame(scores).drop(columns="fold"),
            "predictions.csv": table,
            "summary.csv": period_summary(table, list(STREAMS), N_BOOT),
            "margins.csv": margins({p: table[table["period"] == p] for p in columns.PERIODS}, MARGINS, N_BOOT),
        }
        for name, frame in tables.items():
            frame.to_csv(out / name, index=False)
        tracking.save_record(
            out / "run.json",
            record | {
                "corpus": {"corpus_version": manifest["corpus_version"]},
                "extractors": extractors,
                "settings": {"set": group, "random_seed": RANDOM_SEED, "folds": FOLDS, "n_boot": N_BOOT,
                             "models": {m: model_settings(METHODS[name].make()) for m, (name, _) in STREAMS.items()}},
                "outputs": list(tables),
            },
            args.mlflow,
        )
        log.info("%s:\n%s\n%s", group, tables["summary.csv"].to_string(), tables["margins.csv"].to_string())
    return 0
