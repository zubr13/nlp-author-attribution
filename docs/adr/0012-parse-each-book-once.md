# 0012. Parse each book once and cut chunks out of the parse

- **Status:** Accepted (2026-10-31)
- **Source:** NOTES.md §20; `authorship/extractors/book_parse.py`
- **Quality attributes:** performance efficiency (trade-off with reproducibility of old results)

## Context
The windows of the 19 lengths overlap, so parsing every chunk alone parsed
the same text again and again: 2.69M words for a 0.7M-word Ukrainian corpus.

## Decision
`--parse book` (default): each book is cut into segments of about 500 words
ending at a sentence end; only segments some chunk touches are parsed and
cached as spaCy `DocBin` in `results/parses/`; each chunk is cut out with
`Span.as_doc`, and only the StyloMetrix pipe runs on it. `--parse chunk`
keeps the old behaviour and its cache version.

## Alternatives considered
- Keep per-chunk parsing: correct but slow, and it is not a "true" reference
  either (its context starts at an arbitrary window boundary).

## Consequences
- A vector now depends on the text around the chunk, so vectors differ
  slightly from the per-chunk parse, and raw and normalized texts need
  separate stores. All StyloMetrix results were regenerated.
- New lengths or new metrics need no parsing at all.

## Measured effect
Ukrainian words parsed: 2.69M → 0.67M; 927 chunks: 282 s → 80 s (3.5×);
full Ukrainian extraction about 5 minutes. Results: accuracy differences
within ±0.013 and none significant; prediction agreement 86–96%, about as
much as changing the classifier seed. All main conclusions held.
