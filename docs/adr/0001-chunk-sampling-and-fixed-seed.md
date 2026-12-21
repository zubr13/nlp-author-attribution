# 0001. Non-overlapping chunks, a per-author cap and one fixed seed

- **Status:** Accepted (2025-04, revised 2025-04-26)
- **Source:** NOTES.md §6, §9; `authorship/preprocessing/chunks.py`, `authorship/seed.py`
- **Quality attributes:** reproducibility, validity of the evaluation

## Context
Attribution accuracy is measured as a function of text length L (19 lengths,
100 to 3,000 words). Samples have to be comparable across lengths and
authors, independent enough for cross-validation, and identical on every
rerun.

## Decision
- Each book is cut into **non-overlapping** windows of L words; the remainder
  is dropped. Each chunk is tagged with its book.
- At most **40 chunks per author** and length, drawn per book
  (`ceil(40 / B)` windows from each of B books, then downsampled), so every
  book contributes when the text allows.
- **One seed (42)** drives chunk sampling, the Random Forest and the folds.
  Derived seeds come from `seed.stable_seed`, a SHA-256 of the parts, because
  Python's `hash()` is not stable across processes.
- The seed, the cap and the fold count are constants in code, not config
  options (see ADR 0014): saved splits and cached vectors depend on them.

## Alternatives considered
- Sliding windows: more samples, but overlapping text in train and test leaks.
- All chunks, no cap: unbalanced classes; prolific authors dominate.

## Consequences
- Class balance and bounded runtime; reruns give the same chunks.
- At long lengths an author with little text has fewer than 40 chunks (Lesia
  Ukrainka: 8 at 3,000 words), which widens intervals for Ukrainian.

## Measured effect
A fixed-seed regression test checks chunks, splits, per-fold accuracy and
predictions on a synthetic corpus. Changing only the classifier seed (42 → 43)
keeps 88.5–92.8% of predictions and moves mean accuracy by up to 0.009 (§20),
the noise floor used to judge other changes.
