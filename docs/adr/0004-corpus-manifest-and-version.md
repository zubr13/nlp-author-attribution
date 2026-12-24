# 0004. Corpus manifest, corpus_version, and texts kept in git

- **Status:** Accepted (2026-10-29)
- **Source:** NOTES.md §11; `authorship/corpus/manifest.py`, `corpus_manifest.json`
- **Quality attributes:** reproducibility, traceability

## Context
Results depend on the exact texts. Sources change: a Gutenberg book was
updated after the download, and Ukrainian Wikisource pages get edited.
Curating metadata also found errors: `ukrainka/talant.txt` was by Stepan
Vasylchenko, not Lesia Ukrainka.

## Decision
- The texts themselves are committed.
- `corpus_manifest.json` records, per text: author, work, genre, edition,
  source URL, word count, SHA-256, download time, notes on known problems,
  and provenance (Wikisource revision ids, Gutenberg header dates).
- `corpus_version` is a hash of all paths and text hashes, so it changes
  exactly when a text changes. Splits and run records carry it.
- `--verify-sources` re-fetches every source and records `matches_source` or
  `source_changed`, keeping the local copy.

## Alternatives considered
- Download at run time: results would drift with the live sources.
- Manual metadata in a document: not checked against the files.

## Consequences
- Any result can be tied to the exact corpus; a corrected text produces a new
  version and invalidates saved splits.
- Repository size grows with the corpus (about 21 MB of text now).

## Measured effect
The misattributed text was removed (`corpus_version` 73fc221d27c8c09a →
ce892d16d6669b10). This changed UK within_book accuracy by up to 0.095 at
L=100 (§12), the largest single change to the Ukrainian results so far.

**Second correction (2026-12-23):** `koni_ne_vynni` was by Kotsiubynskyi, not
Lesia Ukrainka (ce892d16d6669b10 → 5d56e7ff3e7c055c, NOTES §27). All
Ukrainian results were recomputed. The manifest detected the changed corpus,
but it cannot tell a wrong author: both errors came from a source title that
names none. New texts need their author checked against the source page.
