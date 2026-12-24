"""What one decision of an :class:`~authorship.additive.AdditiveFusion` rests on.

The lead of the chosen author over the second one is a sum, so it can be split
exactly:

- over the blocks (:func:`explain`): n-grams, StyloMetrix, the neural model;
- over the n-grams and their places in the text (:class:`NgramEvidence`). An
  n-gram's share is divided evenly over its occurrences, and every occurrence
  gets a kind (:data:`KINDS`) from where it stands: the same three letters are
  style at the end of a word and topic inside a name. The kinds follow Sapkota
  et al. (2015), "Not all character n-grams are created equal";
- over the StyloMetrix features, which have names (:func:`style_evidence`);
- over the tokens of the neural model (:func:`token_evidence`). A chunk's vector
  is the mean over its tokens, so this split is exact as well, but it only says
  where in the text the evidence is, not what it is.

All numbers are natural logarithms of odds: +0.7 doubles the odds of the chosen
author against the second one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from authorship.additive import AdditiveFusion, Terms
from authorship.fusion import Blocks
from authorship.preprocessing.wordkinds import word_kinds

# In the order in which an occurrence is tested; the first that fits is its kind.
KINDS = ("punctuation", "across", "name", "function", "ending", "stem")
STYLE_KINDS = ("punctuation", "function", "ending")
TOPIC_KINDS = ("name", "stem")


@dataclass(frozen=True)
class Decision:
    """One text: the chosen author, the second one, and what every block adds to the lead of the first."""

    first: str
    second: str
    parts: dict[str, float]  # block name -> its part of the lead, its constant included
    scales: dict[str, float]
    readable: str  # the choice of the base without the correction

    @property
    def lead(self) -> float:
        return sum(self.parts.values())

    def share(self, block: str) -> float:
        """The part of ``block`` in all evidence, for and against."""
        total = sum(map(abs, self.parts.values()))
        return abs(self.parts.get(block, 0.0)) / total if total else 0.0


def explain(model: AdditiveFusion, X: Blocks, terms: list[Terms] | None = None) -> list[Decision]:
    """The decision on every row of ``X``."""
    scores = np.stack([t.scores() for t in terms or model.terms(X)])
    scales = model.scales(list(scores))
    parts = np.einsum("rb,brc->brc", scales, scores)
    names = [name for name, _, _ in model.blocks]
    base = np.tensordot(model.scales_, scores[: len(model.base)], axes=1).argmax(axis=1)
    order = np.argsort(-parts.sum(axis=0), axis=1, kind="stable")
    return [
        Decision(
            first=model.classes_[a],
            second=model.classes_[b],
            parts={n: float(parts[i, row, a] - parts[i, row, b]) for i, n in enumerate(names)},
            scales=dict(zip(names, map(float, scales[row]), strict=True)),
            readable=model.classes_[base[row]],
        )
        for row, (a, b) in enumerate(order[:, :2])
    ]


def pair_weights(model: AdditiveFusion, terms: Terms, decision: Decision, block: str) -> np.ndarray:
    """What one unit of every feature of ``block`` adds to the lead."""
    first, second = np.searchsorted(model.classes_, [decision.first, decision.second])
    return decision.scales[block] * (terms.weights[first] - terms.weights[second])


# ---------------------------------------------------------------------------
# Character n-grams
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NgramEvidence:
    """Every occurrence of a known n-gram in one text, with its share of the lead."""

    text: str
    start: np.ndarray
    length: np.ndarray
    share: np.ndarray
    kind: np.ndarray  # index into KINDS

    def by_kind(self) -> dict[str, float]:
        return {k: float(self.share[self.kind == i].sum()) for i, k in enumerate(KINDS)}

    def by_ngram(self) -> pd.DataFrame:
        """``kind, ngram, count, share``, the strongest first."""
        rows = pd.DataFrame({
            "kind": [KINDS[k] for k in self.kind],
            "ngram": [self.text[s : s + n] for s, n in zip(self.start, self.length, strict=True)],
            "share": self.share,
        })
        table = rows.groupby(["kind", "ngram"], as_index=False).agg(count=("share", "size"), share=("share", "sum"))
        order = table["share"].abs().sort_values(ascending=False, kind="stable").index
        return table.loc[order, ["kind", "ngram", "count", "share"]].reset_index(drop=True)

    def by_character(self) -> np.ndarray:
        """The share of every character: each n-gram's, divided evenly over its characters."""
        out = np.zeros(len(self.text))
        for offset in range(int(self.length.max(initial=0))):
            inside = self.length > offset
            np.add.at(out, self.start[inside] + offset, self.share[inside] / self.length[inside])
        return out


def _kinds(text: str, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    """The kind of every occurrence, from the word it stands in."""
    n = len(text)
    other = np.array([not (c.isalnum() or c.isspace() or c in "'’ʼ") for c in text])
    word_of = np.full(n, -1)
    last = np.zeros(n, dtype=bool)
    names, functions = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for i, (a, b, kind) in enumerate(word_kinds(text)):
        word_of[a:b] = i
        last[b - 1] = True
        names[a:b], functions[a:b] = kind == "name", kind == "function"
    at = [np.minimum(start + k, n - 1) for k in range(int(length.max(initial=0)))]
    inside = [length > k for k in range(len(at))]

    def any_of(flag: np.ndarray) -> np.ndarray:
        return np.any([flag[i] & ok for i, ok in zip(at, inside, strict=True)], axis=0)

    words = np.stack([np.where(ok, word_of[i], -1) for i, ok in zip(at, inside, strict=True)])
    lowest = np.where(words < 0, n, words).min(axis=0)
    across = words.max(axis=0) > lowest
    tests = [any_of(other), across, any_of(names), any_of(functions), any_of(last)]
    return np.select(tests, range(len(tests)), default=len(tests))


def ngram_evidence(vectorizer, text: str, values, weights: np.ndarray) -> NgramEvidence:
    """The occurrences behind ``values`` (the text's row of the TF-IDF matrix) times ``weights``."""
    text = " ".join(text.split())
    shares = np.zeros(len(weights))
    row = values.tocsr()
    shares[row.indices] = row.data * weights[row.indices]
    vocabulary = vectorizer.vocabulary_
    low, high = vectorizer.ngram_range
    found = [
        (i, n, term)
        for n in range(low, min(high, len(text)) + 1)
        for i in range(len(text) - n + 1)
        if (term := vocabulary.get(text[i : i + n])) is not None
    ]
    start, length, term = np.array(found, dtype=int).reshape(-1, 3).T
    count = np.bincount(term, minlength=len(weights))
    return NgramEvidence(text, start, length, shares[term] / count[term], _kinds(text, start, length))


# ---------------------------------------------------------------------------
# StyloMetrix and the neural model
# ---------------------------------------------------------------------------


def style_evidence(values: np.ndarray, weights: np.ndarray, schema: tuple[dict, ...]) -> pd.DataFrame:
    """``code, group, name, z, share`` of every StyloMetrix feature, the strongest first.

    ``z`` is the value in standard deviations from the mean of the training texts.
    """
    table = pd.DataFrame({
        "code": [f["code"] for f in schema],
        "group": [f["category"] for f in schema],
        "name": [f["name_en"] for f in schema],
        "z": values,
        "share": values * weights,
    })
    return table.loc[table["share"].abs().sort_values(ascending=False, kind="stable").index].reset_index(drop=True)


def token_evidence(states: np.ndarray, scaler, weights: np.ndarray) -> np.ndarray:
    """The share of every token, from the encoder's hidden states of one text (tokens × dimensions).

    Relative to the mean of the training texts, like the block's own input:
    the shares add up to the block's part of the lead, without its constant.
    """
    return ((states - scaler.mean_) / scaler.scale_) @ weights / len(states)


# ---------------------------------------------------------------------------
# Is the explanation true?
# ---------------------------------------------------------------------------


def _joined(a: str, b: str) -> str | None:
    """``a`` and ``b`` as one string if one contains the other or they share all but one character of the shorter."""
    if a.strip() in b or b.strip() in a:
        return max(a, b, key=len)
    size = min(len(a), len(b)) - 1
    if size >= 2 and a[-size:] == b[:size]:
        return a + b[size:]
    if size >= 2 and b[-size:] == a[:size]:
        return b + a[size:]
    return None


def fold_overlaps(table: pd.DataFrame, text: str) -> pd.DataFrame:
    """:meth:`NgramEvidence.by_ngram` with the overlapping n-grams of one kind joined into one row.

    "ові", "ові " and "ві " are one ending, and "Макс", "акси" and "ксим",
    which stand in ``text`` as "Максим" every time, are one name. ``core`` is
    the strongest n-gram of the row and ``count`` its occurrences; the shares
    still add up to the same sum.
    """
    heads: list[dict] = []
    for row in table.to_dict("records"):
        for head in heads:
            joined = _joined(head["ngram"], row["ngram"]) if row["kind"] == head["kind"] else None
            if joined is None or row["share"] * head["share"] < 0:
                continue
            always = row["count"] == head["count"] == text.count(joined)
            if always or joined in (head["ngram"], row["ngram"]):
                head["share"] += row["share"]
                head["ngram"] = joined if always else head["ngram"]
                break
        else:
            heads.append(row | {"core": row["ngram"]})
    folded = pd.DataFrame(heads, columns=[*table.columns, "core"])
    order = folded["share"].abs().sort_values(ascending=False, kind="stable").index
    return folded.loc[order].reset_index(drop=True)


def split_words(text: str) -> tuple[list[str], np.ndarray]:
    """The whitespace-separated words of ``text`` and, for every character, the index of its word.

    A space belongs to the word before it.
    """
    words = text.split(" ")
    return words, np.repeat(np.arange(len(words)), [len(w) + 1 for w in words])[: len(text)]


def named_words(evidence: NgramEvidence, share: float) -> np.ndarray:
    """Indices of the ``share`` of words with the strongest evidence for the chosen author."""
    words, word_of = split_words(evidence.text)
    total = np.bincount(word_of, weights=evidence.by_character(), minlength=len(words))
    return np.sort(np.argsort(-total, kind="stable")[: max(1, round(share * len(words)))])


def random_words(words: list[str], like: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """As many random words as ``like`` has, of the same lengths; they may be the same words."""
    lengths = np.array([len(w) for w in words])
    chosen = [
        rng.choice(np.flatnonzero(lengths == n), size=k, replace=False)
        for n, k in zip(*np.unique(lengths[like], return_counts=True), strict=True)
    ]
    return np.sort(np.concatenate(chosen))


def without(words: list[str], removed: np.ndarray) -> str:
    gone = set(removed.tolist())
    return " ".join(w for i, w in enumerate(words) if i not in gone)
