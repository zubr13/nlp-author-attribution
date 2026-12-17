"""Train/test assignments, saved per (language, mode, length) and reused.

``within_book``: stratified K-fold on chunk labels (book-level info ignored).

``cross_book``: in each of R rounds, hold out the r-th book of every author,
train on all other chunks, test on held-out books. R is the minimum, across
authors, of the number of books with chunks. Test chunks whose text also
occurs in a training book of the same author are excluded (the Vynnychenko
volumes reprint some stories).

Saved to ``results/splits/<lang>/<mode>_<L>.json`` with the
``corpus_version``, and reused while the corpus, the parameters and the
chunks are unchanged.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from authorship import paths
from authorship.preprocessing.chunks import Sample, text_key
from authorship.seed import RANDOM_SEED

Mode = Literal["within_book", "cross_book"]
N_FOLDS = 5
# A cross_book test chunk is excluded when at least this share of its word
# 8-grams also occurs in another book by the same author. Between different
# English books the share never exceeded 0.05; Vynnychenko reprints are 0.1-0.7.
OVERLAP_NGRAM = 8
OVERLAP_THRESHOLD = 0.10

log = logging.getLogger(__name__)


def split_path(lang: str, mode: str, length: int) -> Path:
    return paths.SPLITS_DIR / lang / f"{mode}_{length}.json"


def split_params(mode: str) -> dict:
    if mode == "within_book":
        return {"seed": RANDOM_SEED, "max_folds": N_FOLDS}
    return {
        "overlap_ngram": OVERLAP_NGRAM,
        "overlap_threshold": OVERLAP_THRESHOLD,
        "ignore_cross_author_ngrams": True,
    }


def _overlap_shingles(text: str) -> set[int]:
    """Hashed word n-grams, lowercased, with ї/ґ folded so that editions in
    different orthographies still match."""
    words = re.findall(r"\w+", text.lower().replace("ї", "і").replace("ґ", "г"))
    n = OVERLAP_NGRAM
    return {hash(tuple(words[i : i + n])) for i in range(len(words) - n + 1)}


@functools.cache
def _book_shingles(path: Path) -> frozenset[int]:
    return frozenset(_overlap_shingles(path.read_text(encoding="utf-8", errors="replace")))


@functools.cache
def _cross_author_shingles(corpus_dir: Path) -> frozenset[int]:
    """N-grams found in books of more than one author.

    These are formulaic rather than reprinted text (tables of contents such as
    "chapter i chapter ii ...", stock phrases) and are ignored when measuring
    overlap.
    """
    per_author = [
        frozenset().union(*(_book_shingles(p) for p in sorted(d.glob("*.txt"))))
        for d in sorted(p for p in corpus_dir.iterdir() if p.is_dir())
    ]
    common: set[int] = set()
    for i, a in enumerate(per_author):
        for b in per_author[i + 1 :]:
            common |= a & b
    return frozenset(common)


def clear_caches() -> None:
    """Forget the book n-grams (they are kept for all lengths of one corpus)."""
    _book_shingles.cache_clear()
    _cross_author_shingles.cache_clear()


def within_book_chunks(samples: list[Sample]) -> tuple[int, list[dict]]:
    """Stratified k-fold on chunk labels; books are ignored."""
    from sklearn.model_selection import StratifiedKFold

    y = np.array([s.author for s in samples])
    counts = pd.Series(y).value_counts().sort_index()
    for author, n in counts[counts < N_FOLDS].items():
        log.warning("author %s has only %d chunks (< %d folds)", author, n, N_FOLDS)
    n_folds = min(N_FOLDS, int(counts.min()))
    if n_folds < N_FOLDS:
        log.warning("smallest class has %d samples; using %d folds", n_folds, n_folds)
    fold = np.full(len(y), -1)
    if n_folds >= 2:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
        for k, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            fold[te] = k
    chunks = [
        {"text_sha256": text_key(s.text), "author": s.author, "book": s.book, "fold": int(f)}
        for s, f in zip(samples, fold, strict=True)
    ]
    return n_folds, chunks


def cross_book_chunks(
    samples: list[Sample], corpus_dir: Path
) -> tuple[list[dict], list[dict]]:
    """Round r holds out the r-th book (sorted) of every author.

    Rounds = the smallest number of books with at least one chunk, across
    authors. Each test chunk records the share of its n-grams found in the
    author's other books, ignoring n-grams shared between authors; at or
    above ``OVERLAP_THRESHOLD`` it is excluded.
    """
    common = _cross_author_shingles(corpus_dir)
    books = {
        a: sorted({s.book for s in samples if s.author == a})
        for a in sorted({s.author for s in samples})
    }
    n_rounds = min(len(b) for b in books.values())
    rounds = [{"round": r, "test_books": {a: books[a][r] for a in books}} for r in range(n_rounds)]

    chunks: list[dict] = []
    for s in samples:
        r = books[s.author].index(s.book)
        entry: dict[str, Any] = {"text_sha256": text_key(s.text), "author": s.author, "book": s.book}
        if r >= n_rounds:
            entry |= {"test_round": None, "overlap": None, "excluded": False}
        else:
            others = [
                _book_shingles(corpus_dir / s.author / f"{b}.txt")
                for b in books[s.author]
                if b != s.book
            ]
            grams = _overlap_shingles(s.text) - common
            shared = sum(1 for g in grams if any(g in o for o in others))
            overlap = shared / len(grams) if grams else 0.0
            entry |= {
                "test_round": r,
                "overlap": round(overlap, 4),
                "excluded": overlap >= OVERLAP_THRESHOLD,
            }
        chunks.append(entry)
    return rounds, chunks


def load_or_build_split(
    mode: str,
    lang: str,
    length: int,
    samples: list[Sample],
    corpus_dir: Path,
    corpus_version: str,
) -> dict:
    """Saved split if it matches the corpus version, parameters and samples; otherwise a new one."""
    path = split_path(lang, mode, length)
    keys = [text_key(s.text) for s in samples]
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (
            saved.get("corpus_version") == corpus_version
            and saved.get("params") == split_params(mode)
            and [c["text_sha256"] for c in saved["chunks"]] == keys
        ):
            return saved
        log.info("split %s/%s is out of date; rebuilding", lang, path.name)

    split: dict = {
        "lang": lang,
        "mode": mode,
        "length": length,
        "corpus_version": corpus_version,
        "params": split_params(mode),
    }
    if mode == "within_book":
        split["n_folds"], split["chunks"] = within_book_chunks(samples)
    else:
        split["rounds"], split["chunks"] = cross_book_chunks(samples, corpus_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return split


def split_masks(
    split: dict, valid: np.ndarray
) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
    """``(fold_or_round, train, test, n_excluded)`` for every fold or round of a saved split.

    In ``cross_book``, training uses every chunk outside the held-out books
    and overlapping test chunks are dropped from the test set only. Rows with
    NaN features (``~valid``) are in neither set.
    """
    chunks = split["chunks"]
    if split["mode"] == "within_book":
        fold = np.array([c["fold"] for c in chunks])
        if split["n_folds"] < 2:
            log.warning("not enough samples for CV (%d folds)", split["n_folds"])
            return []
        return [(k, valid & (fold != k), valid & (fold == k), 0) for k in range(split["n_folds"])]

    test_round = np.array([-1 if c["test_round"] is None else c["test_round"] for c in chunks])
    excluded = np.array([c["excluded"] for c in chunks])
    masks = []
    for r in range(len(split["rounds"])):
        held_out = test_round == r
        masks.append(
            (r, valid & ~held_out, valid & held_out & ~excluded, int((valid & held_out & excluded).sum()))
        )
    return masks
