"""Chunks: non-overlapping windows of L whitespace tokens of a book.

Every window of a book is a candidate; each author contributes at most
``MAX_SAMPLES_PER_AUTHOR`` chunks, drawn deterministically. A chunk is
identified everywhere (vector cache, splits, predictions) by :func:`text_key`.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path

from authorship.preprocessing import textnorm
from authorship.seed import RANDOM_SEED, stable_seed

MAX_SAMPLES_PER_AUTHOR = 40


@dataclass
class Sample:
    author: str
    text: str
    book: str  # file stem, unique per (author) corpus
    path: Path
    start: int  # window [start, end) in the raw whitespace tokens of the book
    end: int


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def load_book_tokens(book_path: Path, normalize: bool) -> tuple[list[str], list[bool] | None]:
    """Whitespace tokens of a book and, with ``normalize``, which are the author's text."""
    raw = book_path.read_text(encoding="utf-8", errors="replace")
    return textnorm.book_tokens(raw) if normalize else (raw.split(), None)


def _chunk_text(tokens: list[str], keep: list[bool] | None, i: int, length: int) -> str:
    window = slice(i * length, (i + 1) * length)
    if keep is None:
        return " ".join(tokens[window])
    return textnorm.normalize_chunk(tokens[window], keep[window])


def build_samples(
    corpus_dir: Path, expected_authors: Set[str], length: int, normalize: bool = False,
    cap: int | None = None,
) -> list[Sample]:
    """Per ``.txt`` non-overlapping windows, fair per-file subsample, at most ``cap`` per author (``MAX_SAMPLES_PER_AUTHOR`` by default).

    Chunks are drawn per book, then a global ``cap`` per author so that cross-book
    rounds (which hold out one file at a time) can still have material from
    every other file in training.

    Windows are counted on the raw tokens, so ``normalize`` gives the same
    passages in the same order, as :func:`textnorm.normalize_chunk` text.
    """
    cap = MAX_SAMPLES_PER_AUTHOR if cap is None else cap
    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"corpus directory missing: {corpus_dir}. Run download_corpus.py first."
        )
    author_dirs = [p for p in corpus_dir.iterdir() if p.is_dir()]
    authors_found = {p.name for p in author_dirs}
    missing = expected_authors - authors_found
    if missing:
        raise RuntimeError(
            f"missing authors in {corpus_dir}: {sorted(missing)}. "
            "Re-run download_corpus.py."
        )

    by_author: dict[str, list[Sample]] = {}
    for author_dir in sorted(author_dirs):
        a = author_dir.name
        if a not in expected_authors:
            continue
        book_paths = sorted(author_dir.glob("*.txt"))
        n_b = len(book_paths)
        if n_b < 1:
            continue
        k_cap = (cap + n_b - 1) // n_b
        pool: list[Sample] = []
        for bi, book_path in enumerate(book_paths):
            book = book_path.stem
            toks, keep = load_book_tokens(book_path, normalize)
            n_chunks = len(toks) // length
            if not n_chunks:
                continue
            take_n = min(k_cap, n_chunks)
            rng = random.Random(stable_seed("booksamp", a, book, length, RANDOM_SEED, bi))
            jidx = list(range(n_chunks))
            rng.shuffle(jidx)
            for ji in jidx[:take_n]:
                pool.append(Sample(
                    author=a, text=_chunk_text(toks, keep, ji, length), book=book,
                    path=book_path, start=ji * length, end=(ji + 1) * length,
                ))
        if len(pool) > cap:
            rng2 = random.Random(
                stable_seed("downsample", a, length, RANDOM_SEED)
            )
            j2 = list(range(len(pool)))
            rng2.shuffle(j2)
            pool = [pool[i] for i in j2[:cap]]
        by_author[a] = pool

    return [s for a in sorted(by_author) for s in by_author[a]]
