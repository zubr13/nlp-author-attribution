# 0026. The hybrid: neural embeddings as a third fusion block, StyloMetrix kept to explain

- **Status:** Accepted (2026-12-23)
- **Source:** plan step 4; `authorship/models.py`, `authorship/runs/common.py`, `authorship/interpretation.py`, `authorship/stats.py`
- **Quality attributes:** modifiability (scenario M2), transparency, validity of the evaluation

## Context
On unseen Ukrainian books the char SVM and the neural model are level, and
each is right on many chunks the other gets wrong (NOTES §27). ADR 0017
promised that a third block is one registry entry, but its two blocks read the
text and the vectors of one extractor. The hybrid needs two extractors.

## Decision
- **Third block:** logistic regression on the Modern-LiBERTa embeddings, next
  to the char SVM and logistic regression on StyloMetrix
  (`models.HYBRID_BLOCKS`). `FUSION_BLOCKS` keeps its two, because English has
  no encoder and the two-block results stay comparable.
- **A method names the extractors it reads** besides the run's own
  (`Method.extractors`). The pipeline loads their cached vectors, aligned by
  chunk hash, and the run record lists them (`extra_extractors`). NaN vectors
  there are an error, so every method is still tested on the same chunks.
- **Five variants:** `hybrid_mean`, `hybrid_weighted`, `hybrid_stacking`, and
  two weighted pairs that leave a block out: `hybrid_char_neural` (no
  StyloMetrix) and `hybrid_style_neural` (no n-grams).
- **The main comparison is `hybrid_weighted` against the char SVM.** ADR 0017
  had already named weighting the safe default, before any hybrid result. The
  other variants are exploratory: the best of five on the same test books
  would look better than it is.
- **Explanations:** `authorship importance --method hybrid_weighted` shuffles a
  whole block, or one StyloMetrix group inside its block, and counts the
  decisions that change.
- **Success criterion of the dissertation** (eq. 1.1), now a command:
  `authorship stats groups` pools the chunks over four groups of lengths and
  asks for a macro-F1 not below the best single block in any group and above
  it in at least one.

## Alternatives considered
- Adding the block to `FUSION_BLOCKS`, as the plan said: changes the committed
  two-block results and breaks them for English.
- Joining all vectors into one matrix (early fusion): 1,024 embedding
  dimensions would drown the 105 StyloMetrix features, and the
  contribution of each could not be shown.
- Choosing the strategy by its cross_book score: selects on the test books.

## Consequences
- StyloMetrix is in the hybrid for the explanation, not for accuracy (below).
  What it can explain is small: shuffling it changes 2% of the decisions.
- **Threat to validity:** most of the hybrid's decisions rest on the encoder,
  which has probably read some of these books (ADR 0025). The gain must be
  confirmed on texts it cannot have seen (plan step 5). *Update (ADR 0027):*
  on unseen columns the hybrid leads the char SVM by 0.013 with four authors
  (significant) and by 0.010 with five (not significant), about as on read
  ones; there it is almost only the neural block.
- Three test rounds and 16 test books: the intervals per length group are wide.

## Measured effect
Ukrainian, corpus version 5d56e7ff3e7c055c, 19 lengths; tests on cross_book.

- **Accuracy**, mean over the lengths:

  | Method | within_book | cross_book | cross macro-F1 |
  |---|---:|---:|---:|
  | Char SVM | 0.977 | 0.877 | 0.821 |
  | Neural, logistic regression | 0.967 | 0.872 | 0.824 |
  | StyloMetrix, logistic regression | 0.885 | 0.724 | 0.669 |
  | Two-block fusion, weighted | 0.984 | 0.863 | 0.822 |
  | **`hybrid_weighted`** | 0.977 | **0.897** | 0.854 |
  | `hybrid_mean` | 0.981 | 0.899 | 0.860 |
  | `hybrid_stacking` | 0.982 | 0.904 | 0.857 |
  | `hybrid_char_neural` (no StyloMetrix) | 0.977 | 0.897 | 0.851 |
  | `hybrid_style_neural` (no n-grams) | 0.967 | 0.873 | 0.828 |

- **Main comparison:** `hybrid_weighted` beats the char SVM by 0.021 (higher at
  14 of 19 lengths, lower at 4, Wilcoxon p = 0.012) and by 0.036 in macro-F1
  (p = 0.002). No single length is significant on its own (McNemar with
  Holm). It also beats the neural model (+0.025, p = 0.002) and the two-block
  fusion (+0.035, p = 0.0001). The gain is at short texts: +0.042 at 100–450
  words, −0.013 at 500–900.
- **StyloMetrix adds no accuracy:** without it the result is the same
  (difference −0.0004, p = 1.0).
- **Strategies:** averaging (+0.024) and stacking (+0.027) gain about as much
  over the char SVM. In the Friedman test over eight methods stacking ranks
  first (3.1), then averaging (3.3), no StyloMetrix (3.7), weighted (3.8) and
  the char SVM (4.4); with a critical difference of 1.39 none of these differ
  significantly.
- **The success criterion is not met.** Macro-F1 of `hybrid_weighted` minus the
  best single block, with the 95% interval against that block:

  | Words | Test chunks | Best block | Difference | Interval |
  |---|---:|---|---:|---|
  | 100–450 | 1,123 | char SVM | +0.039 | −0.006 to 0.082 |
  | 500–900 | 680 | char SVM | −0.014 | −0.055 to 0.027 |
  | 1000–1250 | 263 | neural | +0.006 | −0.031 to 0.021 |
  | 1500–3000 | 490 | neural | −0.004 | −0.010 to 0.004 |

  Averaging and stacking miss it only at 1500–3000 words (−0.020 and −0.040).
  The best block changes with length, and the hybrid must match whichever is
  best in each group.
- **What decides:** the mean weights are 0.69 neural, 0.23 char SVM and 0.07
  StyloMetrix. Shuffling a block changes 64.7%, 11.4% and 1.9% of the
  decisions. In StyloMetrix it is Lexical (1.1%) and Grammar (0.5%); the
  other groups change 0.2% or less. StyloMetrix has weight 0 in 63% of the
  rounds, but its share grows with length (6.1% at 1500–3000 words).
- **Upper bound:** one of the three blocks is right on 95.7% of the chunks,
  so a better combination has room left.
- **Cost of the change** (`se-quality 6335494..`): 15 files in `authorship/` (+390/−43), 6 test files
  (+140/−11, 7 new tests), 2 config files. No new module, no layer violation.
  `fusion.py` gained one accessor, for the importance analysis only; the
  strategies did not change.
- **Cost of a prediction:** training and predicting three rounds at 500 words
  takes 7.6 s, against 2.8 s for the char SVM. The features cost more: the
  encoder needs about 10 minutes for 280 chunks with one worker, StyloMetrix
  about 4. `hybrid_char_neural` has the same accuracy without StyloMetrix.
