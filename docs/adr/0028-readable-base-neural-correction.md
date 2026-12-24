# 0028. Decisions as a sum: a readable base, corrected by the neural model

- **Status:** Proposed (2026-12-24)
- **Source:** plan step 6; `authorship/additive.py`, `authorship/explanation.py`, `authorship/runs/explain.py`
- **Quality attributes:** transparency, validity of the evaluation, modifiability (scenario M2)

## Context
Most decisions of the hybrid (ADR 0026) rest on the neural block, and nobody
can say what a dimension of an embedding means. In an investigation an expert
has to defend the reason for a conclusion, so the decision itself should rest
on features a person can read. The hybrid averages probabilities, and an
average of probabilities cannot be split into the features behind it.

## Decision
- **A sum instead of an average of probabilities.** All three blocks are linear
  models already. `AdditiveFusion` multiplies the class scores of each block by
  one number and adds them. The difference between two authors is then the
  logarithm of the odds between them, and every n-gram, every StyloMetrix
  feature and every part of the text (for the neural block) has an exact share
  in it. Nothing has to be approximated, as SHAP and LIME do.
- **The base decides, the neural model corrects.** The multipliers of the char
  SVM and StyloMetrix are fitted first, without the neural model, which is then
  added to the finished base.
- **When to correct:** `readable_gated` corrects only decisions the base is
  unsure about. Its threshold is the lowest one that loses no accuracy on the
  training chunks. `readable_neural` corrects every decision, `readable` none.
- **Everything is fitted on out-of-fold scores of the training chunks,** with
  the inner folds of ADR 0017.

## Fixed before the first run
Written down before any of the three methods had been tested on the held-out
books, so that the best-looking comparison is not picked afterwards.

1. **Main comparison:** `readable_gated` against `hybrid_weighted`, on
   Ukrainian cross_book, mean accuracy over the 19 lengths. A loss of up to 0.01
   is accepted as the price of the explanation (half of what the hybrid gains
   over the char SVM).
2. **Second comparison:** `readable_gated` against the char SVM, the best method
   that can be read. If it is not better, the neural model is not worth its cost.
3. **Removal test:** at 200, 500 and 1000 words, take the 10% of the words that
   the explanation names first, delete them from the text and decide again. The
   lead over the second author must fall more than after deleting random words
   of the same lengths (20 draws). The same for the sentences the explanation
   of the neural model names, at 500 words.
4. **Stability:** explanations of two texts by one author, from a book not in
   training, must be more alike than those of texts by two authors.
5. **The test books are not new:** steps 4 and 5 have used them. Whatever comes
   out is confirmed on the books of step 10.
