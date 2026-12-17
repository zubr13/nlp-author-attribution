"""Parse each book once, in segments, and cut every chunk out of that parse.

A book is split into segments of about ``PARSE_SEGMENT_WORDS`` words that end
at a sentence end. A segment's spaCy parse is cached under its text hash; a
chunk is the slice of the parses of the segments it touches, made its own Doc.
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from authorship.preprocessing import textnorm
from authorship.preprocessing.chunks import load_book_tokens, text_key

# Each book is parsed once, in segments of about this many words that end at
# a sentence end found within PARSE_SNAP_WORDS after the target.
PARSE_SEGMENT_WORDS = 500
PARSE_SNAP_WORDS = 100
SENTENCE_END = re.compile(r"[.!?…][\"'»”’)\]]*$")
# StyloMetrix wraps the spaCy tokenizer (CustomPreprocessing) and replaces
# these quotes before parsing, so a parsed chunk's text differs from the chunk.
SM_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"'})


@dataclass(frozen=True)
class BookText:
    """A book as spaCy sees it: the words chunks are made of, and parse segments."""

    words: list[str]  # raw tokens, or the normalized tokens that survive normalization
    raw_index: np.ndarray  # raw token index of each word
    bounds: list[int]  # raw token index where each segment starts, then the number of raw tokens
    offsets: np.ndarray  # character offset of each word in " ".join(words), then the total + 1

    def words_in(self, start: int, end: int) -> tuple[int, int]:
        """Word range of the raw token window [start, end)."""
        return int(np.searchsorted(self.raw_index, start)), int(np.searchsorted(self.raw_index, end))

    def segment_of(self, word: int) -> int:
        return int(np.searchsorted(self.bounds, self.raw_index[word], side="right")) - 1

    def segment_words(self, segment: int) -> tuple[int, int]:
        return self.words_in(self.bounds[segment], self.bounds[segment + 1])

    def text(self, w0: int, w1: int) -> str:
        return " ".join(self.words[w0:w1])


def segment_bounds(tokens: list[str]) -> list[int]:
    n = len(tokens)
    bounds = [0]
    for k in range(PARSE_SEGMENT_WORDS, n, PARSE_SEGMENT_WORDS):
        ends = (j for j in range(k, min(k + PARSE_SNAP_WORDS, n)) if SENTENCE_END.search(tokens[j - 1]))
        bounds.append(next(ends, k))
    return bounds + [n]


@functools.lru_cache(maxsize=2)
def book_text(path: str, normalize: bool) -> BookText:
    """Segments are cut on the raw tokens, so raw and normalized books have the same ones."""
    tokens, keep = load_book_tokens(Path(path), normalize)
    if keep is None:
        words, raw_index = tokens, np.arange(len(tokens))
    else:
        normalized = [(i, textnorm.normalize_token(t)) for i, (t, k) in enumerate(zip(tokens, keep, strict=True)) if k]
        kept = [(i, w) for i, w in normalized if w]
        raw_index = np.array([i for i, _ in kept], dtype=np.int64)
        words = [w for _, w in kept]
    offsets = np.concatenate([[0], np.cumsum([len(w) + 1 for w in words])])
    return BookText(words, raw_index, segment_bounds(tokens), offsets)


def parse_segment(nlp, text: str, parse_dir: Path):
    """spaCy parse of ``text`` from the cache, or parsed now and cached.

    Both paths return the doc as read back from the cache, so a vector never
    depends on whether its segments were parsed in this run or an earlier one.
    """
    from spacy.tokens import DocBin

    key = text_key(text.translate(SM_QUOTES))  # what spaCy actually parses
    path = parse_dir / key[:2] / f"{key}.spacy"
    if path.exists():
        data = path.read_bytes()
    else:
        doc = nlp(text, disable=["stylo_metrix"])
        data = DocBin(store_user_data=False, docs=[doc]).to_bytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return next(DocBin().from_bytes(data).get_docs(nlp.vocab))


def chunk_doc(nlp, book: BookText, start: int, end: int, segment_doc: Callable[[int], Any]):
    """The chunk at raw tokens [start, end) as its own Doc, cut out of the segment parses.

    Tokens whose syntactic head lies outside the chunk are attached to the
    chunk's root (spaCy ``Span.as_doc``), as in a parse of the chunk alone.
    """
    from spacy.tokens import Doc

    w0, w1 = book.words_in(start, end)
    if w0 == w1:
        return Doc(nlp.vocab)
    first, last = book.segment_of(w0), book.segment_of(w1 - 1)
    docs = [d for d in map(segment_doc, range(first, last + 1)) if d is not None]
    merged = docs[0] if len(docs) == 1 else Doc.from_docs(docs, ensure_whitespace=True)
    base = book.offsets[book.segment_words(first)[0]]
    span = merged.char_span(int(book.offsets[w0] - base), int(book.offsets[w1] - base - 1))
    if span is None or span.text != book.text(w0, w1).translate(SM_QUOTES):
        raise RuntimeError(f"chunk [{start}, {end}) of {book} does not align with its segment parses")
    return span.as_doc()
