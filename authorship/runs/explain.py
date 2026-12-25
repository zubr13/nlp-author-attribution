"""What the decisions of the readable base and its neural correction rest on (``authorship explain``).

``run`` reads the feature cache only. ``removal`` deletes the words and
sentences that the explanations name and decides again; it extracts the
features of the shortened texts, so it needs the language models.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import re
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from authorship import cache, explanation, paths, tracking
from authorship.additive import AdditiveFusion, Terms
from authorship.corpus import CORPORA
from authorship.corpus.manifest import corpus_state
from authorship.evaluation import feature_matrix, model_inputs
from authorship.explanation import KINDS, Decision, NgramEvidence, ngram_evidence, pair_weights
from authorship.extractors import neural
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.registry import EXTRACTORS
from authorship.fusion import Blocks
from authorship.models import METHODS, model_settings
from authorship.preprocessing.chunks import Sample, text_key
from authorship.runs import common
from authorship.runs.explain_examples import examples
from authorship.seed import RANDOM_SEED, seed_everything
from authorship.splits import split_masks, split_params
from authorship.stats import LENGTH_GROUPS, calibration, clustered_mean

LANG, MODE = "uk", "cross_book"
METHOD = "readable_gated"  # the decisions that are explained
CALIBRATED = ("readable", "readable_neural", "readable_gated", "hybrid_weighted")
NGRAMS, STYLE, NEURAL = "char_svm", "logreg", "neural_logreg"  # its blocks
TOP = 20  # n-grams compared by the stability test
REMOVED = 0.10  # of the words
RANDOM_DRAWS = 20
EXAMPLE_LENGTH = 500
MODEL_DRAWS = 3  # when every draw goes through the language models
SENTENCE = re.compile(r"[.!?…]+[»”\")]*$")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Round:
    """The explained model of one cross_book round, and its decisions on the held-out books."""

    length: int
    index: int
    spec: ExtractorSpec
    model: AdditiveFusion
    train: Blocks
    test: Blocks
    books: np.ndarray  # of the held-out texts
    y_train: np.ndarray
    y_test: np.ndarray
    terms: list[Terms]
    decisions: list[Decision]

    def ngrams(self, row: int, decision: Decision | None = None) -> NgramEvidence:
        weights = pair_weights(self.model, self.terms[0], decision or self.decisions[row], NGRAMS)
        return ngram_evidence(self.model.models_[0][0], self.test.inputs["text"][row], self.terms[0].values[row], weights)


def _specs() -> tuple[ExtractorSpec, dict[str, ExtractorSpec]]:
    return EXTRACTORS["stylometrix"].spec(LANG, "book", False), common.extra_specs([METHOD], LANG, "book", False)


def _data(length: int, version: str) -> tuple[Blocks, np.ndarray, np.ndarray, list, ExtractorSpec]:
    spec, extra = _specs()
    data = common.length_data(CORPORA[LANG], MODE, length, spec, version)
    texts = np.array([s.text for s in data.inputs], dtype=object)
    X = model_inputs("blocks", data.features, texts, common.extra_inputs(extra, data.inputs))
    if not isinstance(X, Blocks):
        raise TypeError(f"{METHOD} is not a fusion")
    _, y, valid = feature_matrix(data.features)
    return X, y, data.features["book"].to_numpy(), split_masks(data.split, valid), spec


def rounds(length: int, version: str) -> Iterator[Round]:
    X, y, books, masks, spec = _data(length, version)
    for index, train, test, _ in masks:
        model = METHODS[METHOD].make().fit(X[train], y[train])
        terms = model.terms(X[test])
        decisions = explanation.explain(model, X[test], terms)
        yield Round(length, index, spec, model, X[train], X[test], books[test], y[train], y[test], terms, decisions)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _decision_rows(r: Round) -> list[dict]:
    rows = []
    for i, d in enumerate(r.decisions):
        kinds = r.ngrams(i).by_kind()
        rows.append(
            {"length": r.length, "round": r.index, "text_sha256": text_key(r.test.inputs["text"][i]),
             "book": r.books[i], "author": r.y_test[i], "first": d.first, "second": d.second,
             "readable": d.readable, "corrected": d.scales[NEURAL] > 0, "lead": d.lead,
             "ngrams": d.parts[NGRAMS], "stylometrix": d.parts[STYLE], "neural": d.parts[NEURAL],
             "neural_share": d.share(NEURAL)}
            | {f"ngrams_{k}": kinds[k] for k in KINDS}
        )
    return rows


def _alike(r: Round) -> list[dict]:
    """For every author: how many of the ``TOP`` n-grams that speak for them two held-out texts share.

    Both texts are explained with the same weights, those for the author
    against the mean of the others, so only the texts differ: two by this
    author, or one by this author and one by somebody else.
    """
    terms = r.terms[0]
    centred = terms.weights - terms.weights.mean(axis=0)
    rows = []
    for a, author in enumerate(r.model.classes_):
        shares = terms.values.multiply(centred[a]).tocsr()
        tops = [set(row.indices[np.argsort(-row.data, kind="stable")[:TOP]]) for row in shares]
        own, other = np.flatnonzero(r.y_test == author), np.flatnonzero(r.y_test != author)
        same = [len(tops[i] & tops[j]) / TOP for k, i in enumerate(own) for j in own[k + 1 :]]
        different = [len(tops[i] & tops[j]) / TOP for i in own for j in other]
        if same and different:
            rows.append({"length": r.length, "round": r.index, "author": author, "n_texts": len(own),
                         "same_author": np.mean(same), "other_author": np.mean(different)})
    return rows


def _length(length: int, version: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"decisions": [], "stability": [], "probabilities": []}
    for r in rounds(length, version):
        out["decisions"] += _decision_rows(r)
        out["stability"] += _alike(r)
        for name in CALIBRATED:
            model = r.model if name == METHOD else METHODS[name].make().fit(r.train, r.y_train)
            proba = model.predict_proba(r.test)
            truth = np.searchsorted(model.classes_, r.y_test)
            out["probabilities"] += [
                {"length": length, "method": name, "top": p.max(), "right": p.argmax() == t, "truth": p[t],
                 "squared": float(((p - (np.arange(len(p)) == t)) ** 2).sum())}
                for p, t in zip(proba, truth, strict=True)
            ]
    log.info("L=%d: %d decisions", length, len(out["decisions"]))
    return out


def _parallel(function, lengths: list[int], version: str, workers: int) -> list:
    if workers == 1:
        return [function(n, version) for n in lengths]
    with cache.environment(cache.worker_threads(workers)), ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, lengths, [version] * len(lengths)))


def summary(decisions: pd.DataFrame, groups: Sequence[tuple[int, int]]) -> pd.DataFrame:
    """Per group of lengths: how far the decisions rest on what can be read."""
    rows = []
    for low, high in [(int(decisions["length"].min()), int(decisions["length"].max())), *groups]:
        d = decisions[decisions["length"].between(low, high)]
        if d.empty:
            continue
        kinds = d[[f"ngrams_{k}" for k in KINDS]].abs()
        base = d["readable"] == d["author"]
        final = d["first"] == d["author"]
        rows.append(
            {"lengths": f"{low}-{high}", "n": len(d), "accuracy": final.mean(), "accuracy_base": base.mean(),
             "corrected": d["corrected"].mean(), "changed": (d["readable"] != d["first"]).mean(),
             "changed_to_right": (final & ~base).mean(), "changed_to_wrong": (base & ~final).mean(),
             "neural_share": d["neural_share"].mean(),
             "neural_share_corrected": d.loc[d["corrected"], "neural_share"].mean()}
            | (kinds.sum() / kinds.to_numpy().sum()).to_dict()
        )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace, record: dict) -> int:
    """``decisions.csv``, ``summary.csv``, ``calibration.csv`` and ``stability.csv`` in ``results/explain/``."""
    seed_everything()
    corpus = corpus_state()
    parts = _parallel(_length, args.lengths, corpus["corpus_version"], args.workers)
    tables = {k: pd.DataFrame([row for part in parts for row in part[k]]) for k in parts[0]}
    outputs = {
        "decisions.csv": tables["decisions"],
        "summary.csv": summary(tables["decisions"], LENGTH_GROUPS),
        "calibration.csv": calibration(tables["probabilities"]),
        "stability.csv": tables["stability"],
    }
    _save(outputs, args, record | {"corpus": corpus}, "run", {"top_ngrams": TOP, "calibrated": list(CALIBRATED)})
    for name in ("summary.csv", "calibration.csv"):
        log.info("%s\n%s", name, outputs[name].round(3).to_string())
    log.info("n-grams shared: %s", tables["stability"][["same_author", "other_author"]].mean().round(3).to_dict())
    if EXAMPLE_LENGTH in args.lengths:
        text = examples(list(rounds(EXAMPLE_LENGTH, corpus["corpus_version"])))
        (paths.EXPLAIN_DIR / "examples.md").write_text(text, encoding="utf-8")
    return 0


def _save(outputs: dict[str, pd.DataFrame], args: argparse.Namespace, record: dict, name: str, settings: dict) -> None:
    spec, extra = _specs()
    paths.EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    for file, table in outputs.items():
        table.to_csv(paths.EXPLAIN_DIR / file, index=False)
    tracking.save_record(
        paths.EXPLAIN_DIR / f"{name}.json",
        record | {
            "method": METHOD, "mode": MODE, "split_params": split_params(MODE),
            "extractors": {LANG: spec.record()}, "extra_extractors": {e: {LANG: s.record()} for e, s in extra.items()},
            "settings": common.settings(args.lengths) | {"model": model_settings(METHODS[METHOD].make())} | settings,
            "outputs": list(outputs),
        },
        args.mlflow,
    )


# ---------------------------------------------------------------------------
# removal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Shortened:
    """One held-out text, and what is left of it without the named and without random words."""

    row: int
    named: str
    random: list[str]


def _shorten(r: Round, row: int, draws: int) -> Shortened:
    evidence = r.ngrams(row)
    words, _ = explanation.split_words(evidence.text)
    named = explanation.named_words(evidence, REMOVED)
    rng = np.random.default_rng([RANDOM_SEED, r.length, r.index, row])
    drawn = [explanation.random_words(words, named, rng) for _ in range(draws)]
    return Shortened(row, explanation.without(words, named), [explanation.without(words, d) for d in drawn])


def _effect(r: Round, row: int, what: str, before: float, named: float, drawn: list[float]) -> dict:
    """How far the lead over the second author falls without the named part, and without a random one."""
    falls = before - np.array(drawn)
    return {"length": r.length, "round": r.index, "text_sha256": text_key(r.test.inputs["text"][row]),
            "book": r.books[row], "author": r.y_test[row], "evidence": what, "lead": before,
            "fall_named": before - named, "fall_random": falls.mean(),
            "beats_random": float(np.mean(before - named > falls))}


def _ngram_effects(length: int, version: str) -> list[dict]:
    """The n-gram part of the decision, which needs no language model: ``RANDOM_DRAWS`` draws per text."""
    rows = []
    for r in rounds(length, version):
        vectorizer = r.model.models_[0][0]
        for i, d in enumerate(r.decisions):
            short = _shorten(r, i, RANDOM_DRAWS)
            weights = pair_weights(r.model, r.terms[0], d, NGRAMS)
            leads = vectorizer.transform([r.test.inputs["text"][i], short.named, *short.random]) @ weights
            rows.append(_effect(r, i, "n-grams", leads[0], leads[1], list(leads[2:])))
    log.info("L=%d: n-grams of %d texts", length, len(rows))
    return rows


def _sentences(text: str) -> tuple[list[str], np.ndarray]:
    """The words of ``text`` and the number of the sentence each one belongs to."""
    words = text.split()
    ends = np.array([bool(SENTENCE.search(w)) for w in words])
    return words, np.concatenate([[0], np.cumsum(ends)[:-1]])


def _sentence_evidence(text: str, scaler, weights: np.ndarray) -> np.ndarray:
    """What every sentence of ``text`` adds to the neural part of the lead (with the encoder of this process)."""
    encoder = neural.worker_encoder
    words, sentence_of = _sentences(text)
    tokens = encoder.tokenize(" ".join(words))
    word_of = np.repeat(np.arange(len(words)), [len(encoder.tokenize(w)) for w in words])
    if len(word_of) != len(tokens):  # a word that splits differently on its own: its neighbours shift a little
        word_of = np.arange(len(tokens)) * len(words) // len(tokens)
    share = explanation.token_evidence(encoder.hidden_states(tokens), scaler, weights)
    return np.bincount(sentence_of[word_of], weights=share, minlength=sentence_of[-1] + 1)


def _shorten_sentences(r: Round, row: int, evidence: np.ndarray) -> Shortened:
    """What is left without the sentences that speak most for the author per word, and without random ones."""
    words, sentence_of = _sentences(r.test.inputs["text"][row])
    size = np.bincount(sentence_of)
    rng = np.random.default_rng([RANDOM_SEED, r.length, r.index, row, 1])

    def left(order: np.ndarray) -> str:
        n = int(np.searchsorted(np.cumsum(size[order]), REMOVED * len(words))) + 1
        return explanation.without(words, np.flatnonzero(np.isin(sentence_of, order[:n])))

    named = left(np.argsort(-evidence / size, kind="stable"))
    return Shortened(row, named, [left(rng.permutation(len(size))) for _ in range(MODEL_DRAWS)])


def _neural_weights(r: Round, d: Decision) -> np.ndarray:
    """As if the neural model were used, also where the base decided alone."""
    used = replace(d, scales=d.scales | {NEURAL: float(r.model.correction_scales_[-1])})
    return pair_weights(r.model, r.terms[2], used, NEURAL)


def _vectors(name: str, texts: list[str], args: argparse.Namespace) -> np.ndarray:
    """The features of new texts, each on its own, from the cache or extracted into it."""
    extractor = EXTRACTORS[name]
    spec = extractor.spec(LANG, "chunk", False)
    samples = [Sample("", t, "", paths.ROOT, 0, 0) for t in texts]
    cache.fill(extractor.make(spec, args.device), samples, args.workers)
    X, _, valid = feature_matrix(cache.cached_features(spec, samples))
    X[~valid] = np.nan
    return X


def _encoder_pool(args: argparse.Namespace) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=neural.init_worker, initargs=(LANG, args.device))


def _model_effects(length: int, version: str, args: argparse.Namespace) -> list[dict]:
    """The whole decision without the named words, and the neural part without its sentences."""
    fitted = list(rounds(length, version))
    texts = [(r, i) for r in fitted for i in range(len(r.decisions))]
    words = [(r, _shorten(r, i, MODEL_DRAWS)) for r, i in texts]
    log.info("L=%d: the neural model reads %d texts sentence by sentence", length, len(texts))
    with cache.environment(cache.worker_threads(args.workers)), _encoder_pool(args) as pool:
        evidence = pool.map(
            _sentence_evidence,
            [r.test.inputs["text"][i] for r, i in texts],
            [r.model.models_[2][0] for r, _ in texts],
            [_neural_weights(r, r.decisions[i]) for r, i in texts],
        )
        sentences = [(r, _shorten_sentences(r, i, e)) for (r, i), e in zip(texts, evidence, strict=True)]

    whole = [[r.test.inputs["text"][s.row], s.named, *s.random] for r, s in words]
    flat = [t for group in whole for t in group]
    style = _vectors("stylometrix", flat, args)
    cut = [[r.test.inputs["text"][s.row], s.named, *s.random] for r, s in sentences]
    embedded = _vectors("neural", flat + [t for group in cut for t in group], args)

    rows, n = [], 2 + MODEL_DRAWS
    for k, (r, s) in enumerate(words):
        part = slice(k * n, (k + 1) * n)
        if np.isnan(style[part]).any():
            log.warning("L=%d: a text without all StyloMetrix features is left out", length)
            continue
        X = Blocks({"text": np.array(whole[k], dtype=object), "features": style[part], "neural": embedded[part]})
        d = r.decisions[s.row]
        first, second = np.searchsorted(r.model.classes_, [d.first, d.second])
        proba = np.log(r.model.predict_proba(X))
        leads = proba[:, first] - proba[:, second]
        rows.append(_effect(r, s.row, "whole decision", leads[0], leads[1], list(leads[2:]))
                    | {"changed_named": float(proba[1].argmax() != proba[0].argmax()),
                       "changed_random": float(np.mean(proba[2:].argmax(axis=1) != proba[0].argmax()))})
    offset = len(flat)
    for k, (r, s) in enumerate(sentences):
        x = embedded[offset + k * n : offset + (k + 1) * n]
        leads = r.model.models_[2][0].transform(x) @ _neural_weights(r, r.decisions[s.row])
        rows.append(_effect(r, s.row, "neural model", leads[0], leads[1], list(leads[2:])))
    return rows


def removal(args: argparse.Namespace, record: dict) -> int:
    """``removal.csv`` (one row per text and kind of evidence) and ``removal_summary.csv``."""
    seed_everything()
    corpus = corpus_state()
    version = corpus["corpus_version"]
    rows = [row for part in _parallel(_ngram_effects, args.lengths, version, args.workers) for row in part]
    for length in args.model_lengths:
        rows += _model_effects(length, version, args)
    table = pd.DataFrame(rows)
    outputs = {"removal.csv": table, "removal_summary.csv": removal_summary(table)}
    settings = {"removed": REMOVED, "random_draws": RANDOM_DRAWS, "model_draws": MODEL_DRAWS,
                "model_lengths": args.model_lengths}
    _save(outputs, args, record | {"corpus": corpus}, "removal", settings)
    log.info("\n%s", outputs["removal_summary.csv"].round(3).to_string())
    return 0


def removal_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Means per kind of evidence and length; the interval of the difference resamples whole books."""
    rows = []
    for (what, length), g in table.groupby(["evidence", "length"], sort=False):
        difference, low, high = clustered_mean(g["fall_named"] - g["fall_random"], g["book"], g["author"],
                                               ("removal", what, int(length)))
        rows.append({"evidence": what, "length": length, "n": len(g)}
                    | g[["lead", "fall_named", "fall_random"]].mean().to_dict()
                    | {"difference": difference, "difference_lo": low, "difference_hi": high,
                       "named_falls_more": float(np.mean(g["fall_named"] > g["fall_random"]))}
                    | (g[["changed_named", "changed_random"]].mean().to_dict() if "changed_named" in g else {}))
    return pd.DataFrame(rows)
