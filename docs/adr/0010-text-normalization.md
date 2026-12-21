# 0010. Text normalization applied to windows counted on raw tokens

- **Status:** Accepted (2026-10-30)
- **Source:** NOTES.md §17–18; `authorship/preprocessing/textnorm.py`
- **Quality attributes:** validity of the evaluation, reproducibility

## Context
Sources differ in typography per author (Ukrainian quotes: Nechui „“,
Vynnychenko and Kotsiubynsky «»; en dashes only in Ukrainka) and carry
editorial apparatus (Wikisource footnotes: 19.3 tokens per 1,000 in Franko).
Character n-grams could learn editions instead of authors.

## Decision
`textnorm` (versioned rules) removes footnotes, separators and markup, and
maps apostrophes, quotes, dashes and ellipses to one form. **Spelling is
not touched:** Franko's Galician orthography is authorial. Windows are
counted on the raw tokens and only their text is normalized, so a
normalized run uses the same passages and saved splits, and predictions keep
the raw chunk hash.

## Alternatives considered
- Normalizing the files: loses the raw baseline and breaks provenance.
- Normalizing before chunking: different windows, so no paired comparison.

## Consequences
- Raw and normalized runs pair up chunk by chunk in `stats.py compare`.
- Normalized texts need their own feature vectors (a re-extraction).

## Measured effect
82% of UK chunks changed. No difference that matters: all method changes are
under 0.015, no single length significant. The char SVM keeps its lead (UK
cross 0.851 vs. 0.856 raw), so the typography concern was refuted.
