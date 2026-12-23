# 0017. Late fusion with swappable strategies and leak-free inner folds

- **Status:** Accepted (2026-11-01)
- **Source:** NOTES.md §25; `authorship/fusion.py`, `authorship/models.py`
- **Quality attributes:** modifiability (new blocks), validity of the evaluation

## Context
The hybrid method combines stylometric features with other representations.
First question: does StyloMetrix add anything beyond character n-grams? The
architecture must let the neural block (plan step 4) join without changes to
the fusion code.

## Decision
- Each block is a model on one input (`models.FUSION_BLOCKS`: char SVM on
  text, logistic regression on StyloMetrix); their class probabilities are
  combined by a strategy class (`fusion.STRATEGIES`: mean, weighted, stacking).
- No test data in any choice: weights and the stacker are learned from
  out-of-fold probabilities of the training chunks. Inner folds mirror the
  outer split; in cross_book they hold out whole books of every author.
- `PlattSVM` gives the linear SVM probabilities (sigmoid calibration, folds
  shrunk to the smallest author's chunk count).
- Fusion methods are registry entries, so splits, cache, statistics and
  MLflow need no change.

## Alternatives considered
- Early fusion (concatenating features): mixes sparse n-grams with dense
  features and hides each block's contribution.

## Consequences
- A third block is one registry entry. Stacking overfits small out-of-fold
  sets; weighted averaging is the safe default.

## Measured effect
Footprint: `fusion.py` 180 lines; 10 files outside it, +172/−38. Ukrainian
cross_book: `fusion_weighted` 0.835 vs. char SVM 0.856 (−0.021, p 0.010),
because logistic regression is right where the SVM is wrong on only 3.9% of
chunks (oracle 0.893); stacking drops Ukrainka's recall to 0.14. English
gains +0.029 (p 0.0002). The bar for the neural block: be right where the
char SVM is wrong.

**After the corpus correction of 2026-12-23** (NOTES §27): `fusion_weighted`
0.863 vs. char SVM 0.877 in Ukrainian cross_book
(−0.014, p = 0.08), so the loss is no longer significant. Stacking is
level with the char SVM (0.880, p = 0.51): its collapse on Ukrainka is gone
(recall 0.14, now 0.76).
