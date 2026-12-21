# 0005. Saved splits and exclusion of reprinted text in cross_book

- **Status:** Accepted (2026-10-29)
- **Source:** NOTES.md §11–12; `authorship/splits.py`
- **Quality attributes:** reproducibility, validity of the evaluation

## Context
Every method must be evaluated on the same folds and rounds, or the paired
tests of ADR 0009 are invalid. The Ukrainian corpus also contains reprints:
Vynnychenko's `vybrani_tvory_1927` shares stories with `tvory_1930_1` (about
9–12% of 8-word sequences) and `tvory_1929_3`, so a held-out "unseen" book can
contain training text.

## Decision
- Train/test assignments are saved in
  `results/splits/<lang>/<mode>_<L>.json` by chunk text hash, with
  `corpus_version` and the split parameters, and reused while all three
  match. They are committed.
- In cross_book, a test chunk is excluded when 10% or more of its word
  8-grams (lowercased, ї/ґ folded) also occur in the author's other books.
  8-grams found in books of more than one author are ignored (tables of
  contents, stock phrases). Excluded chunks still train in other rounds.
- The texts are not edited.

## Alternatives considered
- Deleting the duplicated stories from the files: changes the source texts
  and their provenance.
- Recomputing splits each run: models compared on different folds.

## Consequences
- Paired comparison of any two methods, chunk by chunk.
- The exclusion is reported per row (`n_excluded`).

## Measured effect
English results were bit-for-bit identical to the previous implementation.
The threshold excludes 143 of 2,712 UK cross_book test chunks (all
Vynnychenko) and none in English; the largest English overlap is 0.018. The
leak had raised UK cross accuracy by 0.006 on average, at most 0.025 (§12).
