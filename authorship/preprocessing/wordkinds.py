"""What a word of a Ukrainian text can say: style (function words) or topic (names and content words).

Used to explain decisions, and to hide the topic of a text
(:mod:`authorship.preprocessing.masking`). Words are looked up in the
dictionary of ``pymorphy3``, which comes with spaCy's Ukrainian models. It sees
no context, so a word that can be a function word counts as one.
"""

from __future__ import annotations

import functools
import re
from typing import Literal

WordKind = Literal["function", "name", "content"]

WORD = re.compile(r"\w+(?:['’ʼ-]\w+)*")
FUNCTION_TAGS = frozenset({"PREP", "CONJ", "PRCL", "NPRO"})  # prepositions, conjunctions, particles, pronouns
NAME_TAGS = frozenset({"Name", "Surn", "Patr", "Geox"})
NOT_IN_DICTIONARY = frozenset({"вже", "уже", "ще", "іще"})
# What can stand between the end of a sentence and the first word of the next one.
SENTENCE_START = re.compile(r"(?:^|[.!?…:]|[—–\-«„“\"(])[\s—–\-«„“\"(]*$")


@functools.cache
def _analyzer():
    import pymorphy3

    return pymorphy3.MorphAnalyzer(lang="uk")


@functools.lru_cache(maxsize=200_000)
def _dictionary(word: str) -> tuple[bool, bool]:
    """Whether ``word`` can be a function word, and whether it can be a name."""
    if word.lower() in NOT_IN_DICTIONARY:
        return True, False
    tags = [parse.tag for parse in _analyzer().parse(word)]
    return any(t.POS in FUNCTION_TAGS for t in tags), any(NAME_TAGS & t.grammemes for t in tags)


@functools.lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    """The dictionary form of ``word``, the most frequent one if there are several."""
    return _analyzer().parse(word)[0].normal_form


@functools.lru_cache(maxsize=200_000)
def grammar(word: str) -> str:
    """The part of speech of ``word`` with its case, number, aspect and tense, such as ``NOUN.gent.plur``."""
    tag = _analyzer().parse(word)[0].tag
    return ".".join(str(v) for v in (tag.POS, tag.case, tag.number, tag.aspect, tag.tense) if v) or "NONE"


def word_kinds(text: str) -> list[tuple[int, int, WordKind]]:
    """``(start, end, kind)`` of every word of ``text``.

    A capital letter inside a sentence makes a word a name; at its start, the
    dictionary has to know the word as one.
    """
    found: list[tuple[int, int, WordKind]] = []
    for match in WORD.finditer(text):
        word = match.group()
        function, name = _dictionary(word)
        kind: WordKind = "content"
        if function:
            kind = "function"
        elif word[0].isupper() and (name or not SENTENCE_START.search(text[max(0, match.start() - 8) : match.start()])):
            kind = "name"
        found.append((match.start(), match.end(), kind))
    return found
