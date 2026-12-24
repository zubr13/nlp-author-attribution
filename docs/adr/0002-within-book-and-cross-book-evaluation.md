# 0002. Two evaluation modes: within_book and cross_book

- **Status:** Accepted (2025-04-25)
- **Source:** NOTES.md §9; `authorship/splits.py`
- **Quality attributes:** validity of the evaluation (functional correctness)

## Context
Chunk-level stratified k-fold lets chunks of the same book appear in training
and test, so topic, names and a book's typography can be learned instead of
the author's style. The intended use is a new text by a known author.

## Decision
Every experiment runs in two modes on the same chunks:
- **within_book:** stratified 5-fold over chunks; an upper bound.
- **cross_book:** in round r, the r-th book of every author is held out and
  all other books train the model. R = the smallest number of books per
  author (UK 3, EN 4). This is the main estimate.

## Alternatives considered
- within_book only: inflated, does not match the use case.
- Leave-one-book-out per author separately: unequal test sets across authors.

## Consequences
- The cross_book estimate has few rounds, so its spread is wide; statistical
  tests (ADR 0009) are needed to read differences.
- The corpus needs several books per author; for Ukrainian this drives the
  corpus work (plan step 10).

## Measured effect
cross_book is consistently harder. Ukrainian mean accuracy over the 19
lengths: char SVM 0.970 within vs. 0.856 cross; logistic regression on
StyloMetrix 0.847 vs. 0.718 (§25).

After the corpus correction of 2026-12-23 (NOTES §27): char SVM
0.977 within vs. 0.877 cross; logistic regression on StyloMetrix
0.885 vs. 0.724.
