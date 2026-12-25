# 0028. Decisions as a sum: a readable base, corrected by the neural model

- **Status:** Accepted (2026-12-24)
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

## Alternatives considered
- **SHAP, LIME or attention weights on the hybrid:** approximate, and they
  explain an embedding by words without saying what the model saw in them. An
  expert could defend the approximation only, not the decision.
- **N-grams alone:** the simplest readable model, and more accurate than this
  base (below). It has no named grammatical features and no way to use the
  neural model where that one is better.
- **Learning the neural model on the errors of the base** (residualized
  similarity, the paper named in the plan): needs many pairs of texts; here a
  round has fewer than 200 training chunks.
- **Weights that change with the length of the text:** would have to be chosen
  on the same 16 test books.

## Consequences
- Every decision comes with its reasons, in numbers that add up to the decision:
  `authorship explain run` writes them for all held-out texts, and
  `results/explain/examples.md` shows seven of them for a reader. The
  attribution command of step 16 can use the same functions.
- **A name in the evidence is a warning, not a proof.** N-grams inside names and
  word stems follow the topic. The explanation therefore says where each n-gram
  stands, and step 7 tests what is left without them.
- **The explanations are also a check of the corpus.** They showed at once that
  editors left traces in the texts: notes on the edition in two stories by Lesia
  Ukrainka and a licence line in one drama, footnote marks (↑) in four authors,
  and three dots typed as one character or as three. The texts are cleaned in step 10
  with a new corpus version, because every Ukrainian result has to be recomputed
  then anyway.
- A part of the text is named for the neural model (its strongest sentences),
  but not a reason. This stays a hint and must not be reported as evidence.
- `hybrid_weighted` stays the most accurate method and the reference.

## Measured effect
Ukrainian, corpus version 5d56e7ff3e7c055c, 19 lengths, cross_book.

- **Accuracy**, mean over the lengths:

  | Method | Accuracy | Macro-F1 | The neural model is used for |
  |---|---:|---:|---:|
  | `hybrid_weighted` (reference) | 0.897 | 0.854 | 100% |
  | `readable_neural` | 0.888 | 0.838 | 100% |
  | **`readable_gated`** | **0.883** | 0.824 | 30% |
  | Char SVM | 0.877 | 0.821 | 0% |
  | `readable` | 0.858 | 0.800 | 0% |

- **Main comparison: not met.** `readable_gated` loses 0.016 against
  `hybrid_weighted` (p = 0.047), more than the 0.01 accepted in advance; 0.034 in
  macro-F1 (p = 0.007).
- **Second comparison: not met.** It leads the char SVM by 0.006, which is not
  significant (p = 0.55). `readable_neural` does (+0.012, p = 0.013) and loses
  0.009 against the hybrid (p = 0.079), but this was not the comparison named in
  advance.
- **StyloMetrix makes the base worse:** `readable` is 0.019 below the char SVM
  alone (p = 0.0005). Its features separate the training books better than new
  books. Its use has to be shown on new topics (step 7) or dropped.
- **Where the rule for correcting fails:** at 500–900 words `readable_gated`
  matches the best block in macro-F1 (+0.002), at 1500–3000 words it is 0.104
  below the neural model. Long texts give few training chunks. On them the base
  is right as often as the corrected model, so the threshold falls to 0 and the
  neural model is not asked.
- **What the decisions rest on:** 70% of them on readable features alone. The
  neural model is used for 50% of the texts of 100–450 words, 24% of 500–900
  and 7% above. It changes 9.2% of all decisions: 5.0% from wrong to right,
  2.3% from right to wrong. Where it is used, it holds two thirds of the evidence.
- **What the n-grams are:** punctuation 19%, function words 14%, word endings
  13%, together 45% style; word stems 36% and names 5%, which can follow the
  topic; 13% stand across two words.
- **Removal test:** met. Lead over the second author (natural logarithm of
  the odds) lost without 10% of the words, held-out books:

  | What decides again | Words | Texts | Lead | Lost without the named part | Without a random one | Difference, 95% interval |
  |---|---:|---:|---:|---:|---:|---|
  | n-grams | 200 | 141 | 1.35 | 2.11 | 0.30 | 1.43 to 2.19 |
  | n-grams | 500 | 140 | 1.42 | 1.81 | 0.20 | 1.15 to 2.06 |
  | n-grams | 1000 | 129 | 3.21 | 4.23 | 0.30 | 2.82 to 5.13 |
  | all three blocks | 500 | 140 | 3.00 | 1.61 | 0.17 | 1.17 to 1.72 |
  | neural model, its sentences | 500 | 140 | 2.72 | 0.88 | 0.01 | 0.82 to 0.93 |

  For the n-grams alone this nearly follows from the arithmetic. The other two
  rows do not: there StyloMetrix and the encoder read the shortened text anew.
  Without the named words the answer changes in 31% of the texts, without random
  ones in 14%; the named words matter more in 84% of the texts. **Change of
  plan:** all three blocks decided again only at 500 words, not at 200 and 1000,
  and with 3 random draws instead of 20, because every text takes the language
  models several seconds.
- **Stability: met.** Two texts by one author share 25% of the 20 n-grams that
  speak most for this author, a text by this author and one by somebody else 8%.
  Both texts come from the same book in the first case, so part of it is the
  book, not the author.
- **Probabilities:** the expected calibration error is 0.041, against 0.068 for the
  hybrid; the log loss is worse (0.368 against 0.327).
- **within_book** (reference): 0.982 for `readable_gated`, 0.977 for the hybrid and
  the char SVM. All methods look equal there.
- **Cost of the change** (`se-quality 5260d47..`): 16 files in `authorship/` and `tools/`
  (+1,181/−30, six new modules), 6 test files (+282/−19), no layer violation. The fusion strategies,
  splits and extractors did not change; the inner folds became a function that
  both fusions use.
