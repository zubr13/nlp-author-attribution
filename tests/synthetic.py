"""A tiny synthetic corpus, stand-in features and extractor specs for the tests."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from authorship.extractors.stylometrix import StyloMetrixSpec
from authorship.preprocessing.chunks import Sample

WORDS = [
    "the", "of", "and", "to", "a", "in", "that", "it", "was", "he", "she", "said", "not", "but",
    "on", "with", "as", "his", "her", "at", "for", "had", "you", "they", "be", "by", "we", "all",
    "so", "one", "upon", "very", "little", "old", "house", "road", "night", "time", "letter", "door",
]
MARKERS = ["upon", "very", "little", "old", "house", "road", "night", "letter"]
# Books per author; each book has BOOK_WORDS words in sentences ending with . ! or ?
TINY_CORPUS = {"ames": 2, "brook": 2, "carver": 3}
BOOK_WORDS = 1300


def author_weights(author: str) -> list[float]:
    """Word distribution of an author: shared base, a few boosted marker words."""
    rng = random.Random(f"weights|{author}")
    weights = [1.0 + rng.random() for _ in WORDS]
    for w in rng.sample(MARKERS, 3):
        weights[WORDS.index(w)] += 2.5
    return weights


def synthetic_book(author: str, book: int, n_words: int = BOOK_WORDS) -> str:
    """Deterministic text: lines of sentences, some words in “curly quotes”."""
    rng = random.Random(f"book|{author}|{book}")
    weights = author_weights(author)
    lines: list[str] = []
    line: list[str] = []
    n = 0
    while n < n_words:
        k = min(rng.randint(5, 14), n_words - n)
        sentence = rng.choices(WORDS, weights, k=k)
        sentence[0] = sentence[0].capitalize()
        if rng.random() < 0.15:
            i = rng.randrange(k)
            sentence[i] = f"“{sentence[i]}”"
        sentence[-1] += rng.choice(".!?")
        line += sentence
        n += k
        if len(line) > 12:
            lines.append(" ".join(line))
            line = []
    lines.append(" ".join(line))
    return "\n".join(lines) + "\n"


def write_corpus(root: Path, books: dict[str, int]) -> Path:
    for author, n_books in books.items():
        d = root / author
        d.mkdir(parents=True)
        for b in range(n_books):
            (d / f"{author}_{b}.txt").write_text(synthetic_book(author, b), encoding="utf-8")
    return root


def marker_features(samples: list[Sample]) -> pd.DataFrame:
    """Relative frequencies of the marker words: a stand-in for StyloMetrix vectors."""
    rows = []
    for s in samples:
        words = [w.strip("“”.!?").lower() for w in s.text.split()]
        rows.append([words.count(m) / len(words) for m in MARKERS])
    df = pd.DataFrame(np.array(rows), columns=[f"F_{m}" for m in MARKERS])
    df.insert(0, "author", [s.author for s in samples])
    df.insert(1, "book", [s.book for s in samples])
    return df


def fake_spec(lang: str = "en", schema: dict[str, str] | None = None, parse: dict | None = None) -> StyloMetrixSpec:
    """A StyloMetrix-shaped spec without StyloMetrix; ``schema`` maps feature code -> group."""
    schema = schema or {"A1": "GROUP_A", "A2": "GROUP_A", "B1": "GROUP_B"}
    params: dict = {
        "extractor": "fake",
        "stylometrix_version": "0",
        "spacy_version": "0",
        "spacy_model": "none",
        "spacy_model_version": "0",
        "metrics": list(schema),
    }
    if parse is not None:
        params["parse"] = parse
    return StyloMetrixSpec(
        lang=lang,
        params=params,
        schema=tuple({"code": c, "category": g, "name_en": c} for c, g in schema.items()),
    )
