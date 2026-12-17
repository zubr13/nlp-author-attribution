"""Text normalization: remove source typography and editorial additions.

The sources differ per author in typography (quotes, apostrophes, dashes,
ellipsis, stress marks) and contain text that is not the author's (Wikisource
footnotes, Gutenberg illustration captions, italics underscores, footnote
references). Character-level models learn these marks as "style".

Chunk windows stay where they are: :func:`book_tokens` returns exactly the
whitespace tokens of the raw book, and only flags which of them are editorial.
:func:`normalize_chunk` drops the flagged tokens of a window and normalizes the
others, so a normalized chunk covers the same passage as its raw version (a
few tokens shorter where editorial text was removed).

Not normalized: spelling. Franko's editions keep Galician orthography
(``лїки``, ``хвилї``); that is part of the source edition, but it cannot be
mapped to modern spelling by character rules.

``python textnorm.py`` writes ``results/normalization/changes.csv``: how often
each rule fired, per author.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

from authorship.corpus import CORPORA

VERSION = 1

APOSTROPHES = "’‘ʼ‛`‚"
DOUBLE_QUOTES = "«»„“”‟"
DASHES = "–‒―"
CYRILLIC = re.compile(r"[\u0400-\u04FF]")
STRESS = {"\u0301", "\u0300"}
MARKUP = re.compile(r"\[\d+\]|\[\*\]|\{\d+\}|[_*↑]")

# Lines that are not the author's text: Wikisource footnote bodies start with
# "↑", separators are "——————" or "* * * * *". A block runs until its brackets
# close (``BRACKET_BLOCK``) or until the next blank line (``FOOTNOTE_BLOCK``).
SEPARATOR_LINE = re.compile(r"[—\-*\s]{3,}")
BRACKET_BLOCK = re.compile(r"\[(?:Illustration|_?Copyright|\*[A-Za-z])")
FOOTNOTE_BLOCK = re.compile(r"\[(?:\d+|\*)\]")

RULES = {
    "editorial_lines": "tokens of footnote bodies, illustration/copyright blocks and separator lines removed",
    "markup": "Gutenberg _italics_ and * markers, footnote references [1] [*] {1}, Wikisource ↑ removed",
    "stress": "combining acute/grave after a Cyrillic letter removed",
    "nfc": "Unicode NFC",
    "apostrophe": f"{APOSTROPHES} -> '",
    "double_quote": f'{DOUBLE_QUOTES} -> "',
    "dash": f"{DASHES} -> —",
    "ellipsis": "… -> ...",
    "empty_token": "tokens left empty by markup removal dropped",
}


def describe() -> dict:
    return {"version": VERSION, "rules": RULES}


def book_tokens(raw: str) -> tuple[list[str], list[bool]]:
    """``raw.split()`` and, per token, whether it is the author's text."""
    tokens: list[str] = []
    keep: list[bool] = []
    depth = 0  # brackets still open in a BRACKET_BLOCK
    in_footnote = False
    for line in raw.splitlines():
        s = line.strip()
        if depth > 0:
            editorial = True
            depth = max(depth + s.count("[") - s.count("]"), 0)
        elif not s:
            editorial = in_footnote = False
        elif in_footnote:
            editorial = True
        elif FOOTNOTE_BLOCK.match(s):
            editorial = in_footnote = True
        elif BRACKET_BLOCK.match(s):
            editorial = True
            depth = max(s.count("[") - s.count("]"), 0)
        else:
            editorial = s.startswith("↑") or SEPARATOR_LINE.fullmatch(s) is not None
        words = line.split()
        tokens += words
        keep += [not editorial] * len(words)
    if tokens != raw.split():
        raise AssertionError("line-wise tokens differ from raw.split()")
    return tokens, keep


def _strip_stress(token: str) -> str:
    chars = unicodedata.normalize("NFD", token)
    out: list[str] = []
    for ch in chars:
        if ch in STRESS and out and CYRILLIC.match(out[-1]):
            continue
        out.append(ch)
    return "".join(out)


def normalize_token(token: str, counts: Counter | None = None) -> str:
    """One token with all character rules applied (may become empty)."""
    c = counts if counts is not None else Counter()
    t, n = MARKUP.subn("", token)
    c["markup"] += n
    c["nfc"] += unicodedata.normalize("NFC", t) != t
    s = _strip_stress(t)
    c["stress"] += len(unicodedata.normalize("NFD", t)) - len(s)
    s = unicodedata.normalize("NFC", s)
    for chars, target, rule in (
        (APOSTROPHES, "'", "apostrophe"),
        (DOUBLE_QUOTES, '"', "double_quote"),
        (DASHES, "—", "dash"),
        ("…", "...", "ellipsis"),
    ):
        for ch in chars:
            k = s.count(ch)
            if k:
                s = s.replace(ch, target)
                c[rule] += k
    return s


def normalize_chunk(tokens: list[str], keep: list[bool], counts: Counter | None = None) -> str:
    """A window of :func:`book_tokens` as normalized text."""
    c = counts if counts is not None else Counter()
    out: list[str] = []
    for tok, k in zip(tokens, keep, strict=True):
        if not k:
            c["editorial_lines"] += 1
            continue
        t = normalize_token(tok, c)
        if t:
            out.append(t)
        else:
            c["empty_token"] += 1
    return " ".join(out)


def change_counts() -> pd.DataFrame:
    """How often each rule fires per author: ``language, author, rule, n, per_1000_tokens, n_tokens``."""
    rows = []
    for lang, corpus in CORPORA.items():
        for author_dir in sorted(d for d in corpus.root.iterdir() if d.is_dir()):
            counts: Counter = Counter()
            n_tokens = 0
            for book in sorted(author_dir.glob("*.txt")):
                tokens, keep = book_tokens(book.read_text(encoding="utf-8", errors="replace"))
                n_tokens += len(tokens)
                normalize_chunk(tokens, keep, counts)
            for rule in RULES:
                rows.append({
                    "language": lang, "author": author_dir.name, "rule": rule, "n": int(counts[rule]),
                    "per_1000_tokens": round(1000 * counts[rule] / max(n_tokens, 1), 3), "n_tokens": n_tokens,
                })
    return pd.DataFrame(rows)
