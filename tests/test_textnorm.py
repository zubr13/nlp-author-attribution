from collections import Counter

import pytest

from authorship.preprocessing import textnorm


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("’Tis", "'Tis"),
        ("п’ять", "п'ять"),
        ("«Так»", '"Так"'),
        ("„так“", '"так"'),
        ("a–b", "a—b"),
        ("так…", "так..."),
        ("_word_", "word"),
        ("word[1]", "word"),
        ("слово↑", "слово"),
        ("за\u0301мок", "замок"),  # stress mark after a Cyrillic letter
        ("cafe\u0301", "café"),  # a Latin accent is kept (NFC)
        ("_", ""),
    ],
)
def test_normalize_token(token, expected):
    assert textnorm.normalize_token(token) == expected


def test_normalize_token_counts_rules():
    c: Counter = Counter()
    textnorm.normalize_token("«за\u0301мок»…", c)
    assert c["double_quote"] == 2
    assert c["stress"] == 1
    assert c["ellipsis"] == 1


def test_book_tokens_flags_editorial_lines():
    raw = "\n".join([
        "First line of text.",
        "[Illustration: a picture",
        "with a caption]",
        "Second line.",
        "* * * * *",
        "[1] A footnote body",
        "that runs on",
        "",
        "↑ Wikisource note",
        "Last line.",
    ])
    tokens, keep = textnorm.book_tokens(raw)
    assert tokens == raw.split()
    kept = [t for t, k in zip(tokens, keep, strict=True) if k]
    assert kept == ["First", "line", "of", "text.", "Second", "line.", "Last", "line."]


def test_normalize_chunk_drops_editorial_and_empty_tokens():
    c: Counter = Counter()
    text = textnorm.normalize_chunk(["«Так»", "_", "note", "кінець…"], [True, True, False, True], c)
    assert text == '"Так" кінець...'
    assert c["editorial_lines"] == 1
    assert c["empty_token"] == 1


def test_describe_is_versioned():
    d = textnorm.describe()
    assert d["version"] == textnorm.VERSION
    assert set(d["rules"]) == set(textnorm.RULES)
