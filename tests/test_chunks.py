"""Chunk windows, book segments and cutting chunks out of segment parses."""

import pytest
import spacy

from authorship.extractors import book_parse as bp
from authorship.preprocessing import chunks
from authorship.preprocessing.chunks import build_samples


def test_build_samples_is_deterministic(tiny_corpus):
    corpus, authors = tiny_corpus
    a = build_samples(corpus, authors, 100)
    b = build_samples(corpus, authors, 100)
    assert [(s.author, s.book, s.start, s.text) for s in a] == [(s.author, s.book, s.start, s.text) for s in b]


def test_build_samples_windows(tiny_corpus):
    corpus, authors = tiny_corpus
    samples = build_samples(corpus, authors, 100)
    assert sorted({s.author for s in samples}) == sorted(authors)
    seen = set()
    for s in samples:
        tokens = s.path.read_text(encoding="utf-8").split()
        assert s.end - s.start == 100 and s.start % 100 == 0
        assert s.text == " ".join(tokens[s.start : s.end])
        assert (s.path, s.start) not in seen
        seen.add((s.path, s.start))


def test_build_samples_caps_per_author(tiny_corpus, monkeypatch):
    corpus, authors = tiny_corpus
    monkeypatch.setattr(chunks, "MAX_SAMPLES_PER_AUTHOR", 7)
    samples = build_samples(corpus, authors, 50)
    for a in authors:
        assert sum(s.author == a for s in samples) == 7


def test_build_samples_missing_author(tiny_corpus):
    corpus, authors = tiny_corpus
    with pytest.raises(RuntimeError, match="missing authors"):
        build_samples(corpus, authors | {"nobody"}, 100)


def test_normalized_samples_cover_the_same_windows(tiny_corpus):
    corpus, authors = tiny_corpus
    raw = build_samples(corpus, authors, 100)
    norm = build_samples(corpus, authors, 100, normalize=True)
    assert [(s.path, s.start, s.end) for s in raw] == [(s.path, s.start, s.end) for s in norm]
    assert any("“" in s.text for s in raw)
    assert not any("“" in s.text for s in norm)


def test_segment_bounds_snap_to_sentence_ends():
    tokens = [f"w{i}." if i % 37 == 36 else f"w{i}" for i in range(2300)]
    bounds = bp.segment_bounds(tokens)
    assert bounds[0] == 0 and bounds[-1] == len(tokens)
    for i, b in enumerate(bounds[1:-1], start=1):
        k = i * bp.PARSE_SEGMENT_WORDS
        assert k <= b < k + bp.PARSE_SNAP_WORDS
        assert bp.SENTENCE_END.search(tokens[b - 1])
        assert not any(bp.SENTENCE_END.search(t) for t in tokens[k - 1 : b - 1])


def test_segment_bounds_without_sentence_ends():
    assert bp.segment_bounds(["w"] * 1200) == [0, 500, 1000, 1200]


@pytest.mark.parametrize("normalize", [False, True])
def test_book_text_matches_sample_text(tiny_corpus, normalize):
    """The check in ``book_vectors``: a window's words are exactly the sample text."""
    corpus, authors = tiny_corpus
    for s in build_samples(corpus, authors, 150, normalize=normalize):
        book = bp.book_text(str(s.path), normalize)
        assert book.text(*book.words_in(s.start, s.end)) == s.text


def test_book_segments_partition_the_words(tiny_corpus):
    corpus, _ = tiny_corpus
    book = bp.book_text(str(corpus / "carver" / "carver_0.txt"), False)
    segments = [book.text(*book.segment_words(s)) for s in range(len(book.bounds) - 1)]
    assert " ".join(segments) == book.text(0, len(book.words))
    assert len(segments) == 3


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(("start", "end"), [(0, 100), (450, 1100), (1200, 1300), (500, 500)])
def test_chunk_doc_cuts_across_segments(tiny_corpus, normalize, start, end):
    corpus, _ = tiny_corpus
    nlp = spacy.blank("en")
    book = bp.book_text(str(corpus / "carver" / "carver_0.txt"), normalize)

    def segment_doc(s):
        return nlp(book.text(*book.segment_words(s)).translate(bp.SM_QUOTES))

    doc = bp.chunk_doc(nlp, book, start, end, segment_doc)
    # Span.as_doc keeps the last token's trailing space; no en/ukr StyloMetrix metric reads it.
    assert doc.text.rstrip() == book.text(*book.words_in(start, end)).translate(bp.SM_QUOTES)


def test_chunk_doc_raises_on_misalignment(tiny_corpus):
    corpus, _ = tiny_corpus
    nlp = spacy.blank("en")
    book = bp.book_text(str(corpus / "ames" / "ames_0.txt"), False)
    with pytest.raises(RuntimeError, match="does not align"):
        bp.chunk_doc(nlp, book, 0, 100, lambda s: nlp("x " + book.text(*book.segment_words(s))))
