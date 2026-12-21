# 0003. Feature cache keyed by text hash and extractor version

- **Status:** Accepted (2026-10-29)
- **Source:** NOTES.md §10; `authorship/cache.py`, `authorship/extractors/base.py`
- **Quality attributes:** performance efficiency, reproducibility, modifiability

## Context
StyloMetrix extraction is the expensive step (a spaCy transformer parse per
chunk). The old cache, one Parquet file per (language, length, mode), held
duplicated vectors (sampling does not depend on the mode) and was
invalidated only when the row count changed, so a new spaCy model or a new
metric would have silently reused stale vectors.

## Decision
One store per language and extractor version:
`results/features/<lang>/<extractor>-<version_id>/vectors.parquet`, indexed
by the SHA-256 of the chunk text. `version_id` is a hash of everything that
determines a vector: package versions, spaCy model and version, the metric
list (custom metrics included) and, for the book parse, segmentation and
normalization settings. Only chunks missing from the store are extracted.

## Alternatives considered
- Keying by (language, length, index): breaks as soon as sampling changes.
- No cache: every classifier change would re-run hours of parsing.

## Consequences
- Shared by all lengths, modes, methods and feature selections; normalized
  texts get their own vectors automatically, since their text hash differs.
- A changed extractor starts a new store instead of corrupting the old one.
- The `Extractor` protocol (ADR 0015) reuses the same cache for any extractor.

## Measured effect
Migration imported 3,800 EN and 3,475 UK vectors; a full rerun from the new
store reproduced `english*.csv` and `ukrainian*.csv` exactly without loading
spaCy. 94 legacy files were removed.
