"""Views of a Ukrainian text that say little about its topic (docs/adr/0029).

Ukrainian marks case, number, tense and aspect in the endings of its words, so a
text without the stems of its content words still shows how the author builds a
sentence. Three views:

- :func:`mask_topic` keeps function words, punctuation and endings;
- :func:`grammar_text` replaces every content word by its grammatical tag;
- :func:`content_lemmas` is the opposite: only what the text is about.
"""

from __future__ import annotations

import functools

from authorship.preprocessing.wordkinds import grammar, lemma, word_kinds

ENDING = 2  # letters of a content word that stay
STEM, NAME, NUMBER = "*", "#", "0"


def _replace(text: str, new) -> str:
    """``text`` with every word replaced by ``new(word, kind)``."""
    out, last = [], 0
    for start, end, kind in word_kinds(text):
        out += [text[last:start], new(text[start:end], kind)]
        last = end
    return "".join([*out, text[last:]])


@functools.lru_cache(maxsize=20_000)
def mask_topic(text: str) -> str:
    """Stems of content words become ``*``, names ``#`` and numbers ``0``: "у великій хаті" → "у *ій *ті"."""

    def new(word: str, kind: str) -> str:
        if word[0].isdigit():
            return NUMBER
        if kind == "function":
            return word
        if kind == "name":
            return NAME
        return STEM + (word[-ENDING:] if len(word) > ENDING + 1 else "")

    return _replace(text, new)


@functools.lru_cache(maxsize=20_000)
def grammar_text(text: str) -> str:
    """Function words as they are, other words as their tags, punctuation marks as words of their own."""

    def new(word: str, kind: str) -> str:
        if word[0].isdigit():
            return NUMBER
        return word.lower() if kind == "function" else grammar(word)

    out, last = [], 0
    for start, end, kind in word_kinds(text):
        out += [*"".join(text[last:start].split()), new(text[start:end], kind)]
        last = end
    return " ".join([*out, *"".join(text[last:].split())])


def content_lemmas(text: str) -> list[str]:
    """The dictionary forms of the content words and names of ``text``, in order."""
    return [
        lemma(text[start:end]) for start, end, kind in word_kinds(text)
        if kind != "function" and not text[start].isdigit()
    ]
