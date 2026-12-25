"""What every method loses when an author writes about something new (``authorship topics``, ADR 0029).

Every column is tested on its own, against training texts chosen by how alike
they are to it in topic: the cosine between TF-IDF vectors of content lemmas.
``CONDITIONS`` says which texts of the author and of the others train the
methods; their number is always the same.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.pipeline import make_pipeline

from authorship import cache, models, paths, tracking
from authorship.config import TopicsConfig
from authorship.corpus import columns
from authorship.evaluation import feature_matrix
from authorship.extractors.registry import EXTRACTORS
from authorship.fusion import Block, Blocks, LateFusion
from authorship.preprocessing.chunks import Sample, build_samples, text_key
from authorship.preprocessing.masking import content_lemmas, grammar_text, mask_topic
from authorship.seed import RANDOM_SEED, seed_everything, stable_seed
from authorship.stats import N_BOOT, contrasts, holm

LANG = "uk"
# condition: which part of each pool, sorted by likeness to the test text, trains (own texts, other authors' texts)
CONDITIONS = {
    "known": ("nearest", "random"),
    "random": ("random", "random"),
    "new": ("farthest", "random"),
    "misleading": ("farthest", "nearest"),
}
# StyloMetrix features that count names and numbers: they follow the topic
TOPIC_FEATURES = frozenset({
    "L_PROPER_NAME", "L_PERSONAL_NAME", "L_FEMININE_NAMES", "L_MASCULINE_NAMES", "L_SURNAMES", "L_GIVEN_NAMES",
    "L_FLAT_MULTIWORD", "L_NUM_CARD", "L_NUM_ORD",
})

log = logging.getLogger(__name__)


class CountedTfidf(TransformerMixin, BaseEstimator):
    """The TF-IDF of ``models._char_vectorizer`` from n-grams counted once for all texts.

    Every test text has its own training texts, so the n-grams would be counted
    thousands of times. The result is the same: n-grams in fewer than two
    training texts are left out, and the weights come from the training texts.
    """

    def fit(self, X, y=None):
        self.kept_ = np.flatnonzero(X.getnnz(axis=0) >= 2)
        self.tfidf_ = TfidfTransformer(sublinear_tf=True).fit(X[:, self.kept_])
        return self

    def transform(self, X):
        return self.tfidf_.transform(X[:, self.kept_])


def _counted_svm():
    return make_pipeline(CountedTfidf(), models._svm())


def _counted_svm_proba():
    return make_pipeline(CountedTfidf(), models.PlattSVM())


def _hybrid(*blocks: Block) -> Callable[[], LateFusion]:
    return partial(LateFusion, blocks, "weighted")


CHAR: Block = ("char_svm", "chars", _counted_svm_proba)
STYLE: Block = ("logreg", "style", models._logreg)
NEURAL: Block = ("neural_logreg", "neural", models._logreg)
# label: (a new model, its input; None for a fusion, which reads several)
METHODS: dict[str, tuple[Callable[[], Any], str | None]] = {
    "char_svm": (_counted_svm, "chars"),
    "stylometrix": (models._logreg, "style"),
    "neural": (models._logreg, "neural"),
    "hybrid_weighted": (_hybrid(CHAR, STYLE, NEURAL), None),
    "hybrid_char_neural": (_hybrid(CHAR, NEURAL), None),
    # without what follows the topic
    "char_svm_masked": (_counted_svm, "masked"),
    "grammar_svm": (_counted_svm, "grammar"),
    "stylometrix_no_names": (models._logreg, "style_no_names"),
    "hybrid_masked": (
        _hybrid(("char_svm_masked", "masked", _counted_svm_proba), ("logreg", "style_no_names", models._logreg), NEURAL),
        None,
    ),
    # added after the first run (ADR 0029): the same weight for both, because the learned weights follow the neural model
    "masked_neural_mean": (
        partial(LateFusion, (("char_svm_masked", "masked", _counted_svm_proba), NEURAL), "mean"), None,
    ),
}


def _loss(method: str, sign: int = 1) -> dict[str, float]:
    return {f"random_{method}": sign, f"misleading_{method}": -sign}


# Fixed before the first run (ADR 0029); all are expected above 0.
COMPARISONS: dict[str, dict[str, float]] = {
    "loss: neural - char_svm": _loss("neural") | _loss("char_svm", -1),
    "loss: neural - stylometrix": _loss("neural") | _loss("stylometrix", -1),
    "misleading: hybrid_weighted - neural": {"misleading_hybrid_weighted": 1, "misleading_neural": -1},
    "misleading: hybrid_weighted - hybrid_char_neural": {
        "misleading_hybrid_weighted": 1, "misleading_hybrid_char_neural": -1,
    },
    "misleading: char_svm_masked - char_svm": {"misleading_char_svm_masked": 1, "misleading_char_svm": -1},
}


# ---------------------------------------------------------------------------
# Which topics do the authors share?
# ---------------------------------------------------------------------------


def _texts() -> pd.DataFrame:
    """``author, period, book, text`` of every column, checked against the manifest."""
    manifest = columns.load_manifest()
    columns.check_texts(manifest, paths.COLUMNS_DIR)
    rows = [
        {"author": author, "period": period, "book": file.removesuffix(".txt"),
         "text": (paths.COLUMNS_DIR / period / author / file).read_text(encoding="utf-8")}
        for period, author, file in (entry["path"].split("/") for entry in manifest["texts"])
    ]
    return pd.DataFrame(rows)


def topic_counts(texts: pd.DataFrame, topics: dict[str, str]) -> pd.DataFrame:
    """Texts per author and topic; a text belongs to the topic it has most words of.

    The share of a topic's words is divided by its mean over the authors, so a
    topic with a longer list does not win by its length.
    """
    lists = {topic: set(words.split()) for topic, words in topics.items()}
    lemmas = [content_lemmas(text) for text in texts["text"]]
    share = pd.DataFrame({t: [np.mean([w in words for w in found]) for found in lemmas] for t, words in lists.items()})
    level = share.groupby(texts["author"].to_numpy()).mean().mean()
    return pd.crosstab(texts["author"], (share / level).idxmax(axis=1).rename("topic")).reindex(columns=list(topics), fill_value=0)


def count(config: TopicsConfig) -> pd.DataFrame:
    """``results/topics/counts.csv``."""
    table = topic_counts(_texts(), config.topics)
    paths.TOPICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.TOPICS_DIR / "counts.csv")
    log.info("texts per author and topic\n%s", table.to_string())
    return table


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------


def neural_likeness(vectors: np.ndarray) -> np.ndarray:
    """The cosine between embeddings, less their mean: a second measure, on which n-grams have no part."""
    centred = vectors - vectors.mean(axis=0)
    centred /= np.linalg.norm(centred, axis=1, keepdims=True)
    return centred @ centred.T


def likeness(texts: list[str]) -> np.ndarray:
    """How alike every two texts are in topic, from 0 to 1."""
    vectors = TfidfVectorizer(analyzer=content_lemmas, min_df=2, sublinear_tf=True).fit_transform(texts)
    return (vectors @ vectors.T).toarray()


def training_rows(row: int, authors: np.ndarray, alike: np.ndarray, pool: int, seed_key: tuple) -> dict[str, dict[str, np.ndarray]]:
    """Per author, the ``nearest``, ``farthest`` and ``random`` third of ``pool`` texts drawn from all but ``row``."""
    out = {}
    for author in np.unique(authors):
        candidates = np.flatnonzero((authors == author) & (np.arange(len(authors)) != row))
        if len(candidates) < pool:
            raise ValueError(f"{author} has {len(candidates)} other texts; the pool needs {pool}")
        rng = np.random.default_rng(stable_seed("topics", author, *seed_key, RANDOM_SEED))
        drawn = rng.permutation(candidates)[:pool]
        ranked = drawn[np.argsort(-alike[row, drawn], kind="stable")]
        n = pool // 3
        out[author] = {"nearest": ranked[:n], "farthest": ranked[-n:], "random": drawn[:n]}
    return out


@dataclass(frozen=True)
class Data:
    """One length: a chunk per text, and every view of it."""

    samples: list[Sample]
    alike: np.ndarray  # between whole texts, rows as in ``samples``
    inputs: dict[str, Any]


def answer(row: int, data: Data, pool: int, length: int, methods: list[str]) -> dict:
    """Every method's answer for one text under every condition."""
    authors = np.array([s.author for s in data.samples])
    books = np.array([s.book for s in data.samples])
    own = authors[row]
    parts = training_rows(row, authors, data.alike, pool, (length, books[row]))
    out = {"length": length, "text_sha256": text_key(data.samples[row].text), "book": books[row], "author": own}
    for condition, (mine, others) in CONDITIONS.items():
        rows = {a: p[mine if a == own else others] for a, p in parts.items()}
        mean = {a: float(data.alike[row, r].mean()) for a, r in rows.items()}
        out[f"likeness_own_{condition}"] = round(mean.pop(own), 4)
        out[f"likeness_others_{condition}"] = round(float(np.mean(list(mean.values()))), 4)
        out[f"closest_{condition}"] = max(mean, key=lambda a: mean[a])
        train = np.concatenate(list(rows.values()))
        for label in methods:
            make, name = METHODS[label]
            x = Blocks(data.inputs, books) if name is None else data.inputs[name]
            model = make().fit(x[train], authors[train])
            out[f"pred_{condition}_{label}"] = model.predict(x[[row]])[0]
    return out


def _data(length: int, texts: pd.DataFrame, by: str, args: argparse.Namespace) -> tuple[Data, dict]:
    """The chunks of ``length`` words and their vectors, extracted if they are missing."""
    samples: list[Sample] = []
    for (period, author), group in texts.groupby(["period", "author"]):
        samples += build_samples(paths.COLUMNS_DIR / str(period), frozenset([str(author)]), length, cap=len(group))
    specs = {name: EXTRACTORS[name].spec(LANG, "book", False) for name in ("stylometrix", "neural")}
    vectors = {}
    for name, spec in specs.items():
        cache.fill(EXTRACTORS[name].make(spec, args.device), samples, args.workers)
        vectors[name] = cache.cached_features(spec, samples)
    style, _, valid = feature_matrix(vectors["stylometrix"])
    neural, _, neural_valid = feature_matrix(vectors["neural"])
    valid &= neural_valid
    kept = [s for s, ok in zip(samples, valid, strict=True) if ok]
    names = np.array([c not in TOPIC_FEATURES for c in specs["stylometrix"].feature_codes])
    raw = [s.text for s in kept]
    chars = partial(CountVectorizer, analyzer="char", ngram_range=(2, 4), lowercase=False)
    words = CountVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), lowercase=False)  # noqa: S106
    inputs = {
        "chars": chars().fit_transform(raw),
        "masked": chars().fit_transform([mask_topic(t) for t in raw]),
        "grammar": words.fit_transform([grammar_text(t) for t in raw]),
        "style": style[valid],
        "style_no_names": style[valid][:, names],
        "neural": neural[valid],
    }
    text_of = texts.set_index(["author", "book"])["text"]
    alike = neural_likeness(neural[valid]) if by == "neural" else likeness([text_of[s.author, s.book] for s in kept])
    return Data(kept, alike, inputs), {n: s.record() for n, s in specs.items()}


def tables(predictions: pd.DataFrame, n_boot: int) -> dict[str, pd.DataFrame]:
    """The summaries that follow from ``predictions.csv``."""
    methods = [m for m in METHODS if f"pred_random_{m}" in predictions]
    sums = {name: w for name, w in COMPARISONS.items() if all(f"pred_{c}" in predictions for c in w)}
    accuracy = contrasts(predictions, {f"{c} {m}": {f"{c}_{m}": 1} for c in CONDITIONS for m in methods}, n_boot)
    accuracy = accuracy.drop(columns=["accuracy_p", "macro_f1_p"])
    accuracy[["condition", "method"]] = accuracy.pop("name").str.split(" ", expand=True)
    accuracy = accuracy[["condition", "method", *accuracy.columns[:-2]]]

    losses = contrasts(predictions, {m: _loss(m) for m in methods}, n_boot).rename(columns={"name": "method"})
    follow = []
    for m in methods:
        wrong = predictions[predictions[f"pred_misleading_{m}"] != predictions["author"]]
        follow.append({"errors": len(wrong),
                       "errors_to_closest": float((wrong[f"pred_misleading_{m}"] == wrong["closest_misleading"]).mean())})
    losses = pd.concat([losses, pd.DataFrame(follow)], axis=1)

    comparisons = contrasts(predictions, sums, n_boot).rename(columns={"name": "comparison"})
    comparisons["accuracy_p_holm"] = holm(comparisons["accuracy_p"])

    alike = predictions.groupby("author")[[c for c in predictions if c.startswith("likeness_")]].mean()
    by_author = pd.DataFrame([
        {"condition": c, "method": m}
        | (predictions[f"pred_{c}_{m}"] == predictions["author"]).groupby(predictions["author"]).mean().to_dict()
        for c in CONDITIONS for m in methods
    ])
    return {"accuracy.csv": accuracy, "losses.csv": losses, "comparisons.csv": comparisons,
            "by_author.csv": by_author, "likeness.csv": alike.reset_index()}


def run(config: TopicsConfig, args: argparse.Namespace, record: dict) -> int:
    """``predictions.csv`` and its summaries in ``results/topics/<likeness>/``."""
    methods = config.methods or list(METHODS)
    if unknown := [m for m in methods if m not in METHODS]:
        raise SystemExit(f"unknown method {', '.join(unknown)}; choose from {', '.join(METHODS)}")
    out = paths.TOPICS_DIR / config.likeness
    seed_everything()
    texts = _texts()
    found: list[dict] = []
    extractors: dict = {}
    for length in config.lengths:
        data, extractors = _data(length, texts, config.likeness, args)
        log.info("=== length %d: %d texts ===", length, len(data.samples))
        with cache.environment(cache.worker_threads(args.workers)):
            found += Parallel(n_jobs=args.workers, verbose=5)(
                delayed(answer)(row, data, config.pool, length, methods) for row in range(len(data.samples))
            )
    predictions = pd.DataFrame(found)
    written = {"predictions.csv": predictions} | tables(predictions, N_BOOT)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in written.items():
        frame.to_csv(out / name, index=False)
    tracking.save_record(
        out / "run.json",
        record | {
            "corpus": {"corpus_version": columns.load_manifest()["corpus_version"]},
            "extractors": extractors,
            "settings": {"random_seed": RANDOM_SEED, "n_boot": N_BOOT, "conditions": CONDITIONS,
                         "topic_features": sorted(TOPIC_FEATURES),
                         "models": {m: models.model_settings(METHODS[m][0]()) for m in methods}},
            "outputs": list(written),
        },
        args.mlflow,
    )
    for name in ("accuracy.csv", "losses.csv", "comparisons.csv"):
        log.info("%s\n%s", name, written[name].round(3).to_string())
    return 0
