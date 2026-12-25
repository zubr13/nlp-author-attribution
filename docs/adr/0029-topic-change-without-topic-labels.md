# 0029. Topic change, tested by how alike two texts are and not by topic labels

- **Status:** Accepted (2026-12-25)
- **Source:** plan step 7; `authorship/runs/topics.py`, `authorship/preprocessing/masking.py`, `configs/topics/columns.yaml`
- **Quality attributes:** validity of the evaluation, transparency, modifiability (scenario M2)

## Context
An investigator rarely has texts by the suspect on the topic of the questioned
text. The plan asks how much every method loses then, and whether statistics and
stylometry make up for what the neural model loses. It names the 558 columns of
step 5 as the first candidate, if several authors write about the same topics.

**They do not, with topic labels.** Counted with word lists for three broad
topics, where every text goes to the topic it has most of (the most generous
count, `results/topics/counts.csv`):

| Author | War and politics | Language and arts | Everyday life and nature |
|---|---:|---:|---:|
| Makarov | 47 | 11 | 4 |
| Portnykov | 103 | 17 | 2 |
| Prokhasko | 24 | 21 | 113 |
| Sodomora | 1 | 29 | 28 |
| Vynnychuk | 24 | 78 | 56 |

- No topic has 15 texts by each of the five authors.
- War with language is the only pair that four authors share, and Claude's
  reading of openings and excerpts shrinks it: about 4 of Makarov's 11 texts and
  9 of Prokhasko's 21 are about language or the arts, and most of
  Portnykov's 17 start from a film or a book and end in politics.
- The word lists agree with that reading in only about two of three texts, so
  they are not good enough to build a test on.

So a test that holds out a labelled topic, or swaps topics between authors, has
to wait for step 10.

## Decision
- **Likeness instead of labels.** Two texts are close in topic when they share
  content words: the cosine of their TF-IDF vectors over the lemmas of content
  words and names (function words are left out). This needs no labels, and every
  text of every author can be tested.
- **One test text at a time.** For each text and each author, 45 other texts by
  that author are drawn and sorted by likeness to the test text. The nearest
  15, the farthest 15 or a random 15 are the author's training texts, one chunk
  each. Only the choice of training texts changes, never the test text or the
  amount of training text.

  | Condition | The author's own texts | The other authors' texts |
  |---|---|---|
  | `known` | nearest | random |
  | `random` | random | random |
  | `new` | farthest | random |
  | `misleading` | farthest | nearest |

  `misleading` is the swap of topics of Altakrori et al.: the topic of the text
  points to everybody but its author.

## Fixed before the first run
Written down and committed before any method was tested under these conditions.

1. **Texts:** all 558 columns, both periods together (step 5 found no difference
   between them), one chunk of 200 and one of 400 words per text, pooled.
2. **The loss of a method** is its accuracy in `random` minus that in
   `misleading`.
3. **Five main comparisons,** with a paired bootstrap over whole test texts within each
   author and Holm's correction over the five:
   1. The neural model loses more than the char SVM (the hypothesis of the plan).
   2. The neural model loses more than StyloMetrix.
   3. In `misleading`, `hybrid_weighted` is more accurate than the neural model.
   4. In `misleading`, `hybrid_weighted` is more accurate than
      `hybrid_char_neural`, the same hybrid without StyloMetrix. **If not,
      StyloMetrix does not raise accuracy on new topics either,** and stays for
      its named features only.
   5. In `misleading`, n-grams with masked topic words are more accurate than
      plain n-grams.
4. **Errors that follow the topic:** the share of the errors in `misleading` that
   go to the author whose training texts are most like the test text. By chance
   it is one in four.
5. **Topic-free variants to compare:** n-grams with content words masked, n-grams
   of grammatical tags, StyloMetrix without its features for names and
   numbers, and a hybrid of masked n-grams, that StyloMetrix and the neural model.

**Known bias, stated in advance:** likeness is measured on words, and n-grams see
words. The test may therefore overstate the loss of the n-grams against that of
the neural model. A larger loss of the neural model would hold in spite of it; a
smaller one could come from it.

## Added after the first run
Not planned in advance, so weaker evidence than the five comparisons:

- **A second measure of likeness** (`configs/topics/neural_likeness.yaml`): two texts
  are close when their neural embeddings are. This turns the known bias round,
  because now the neural model is tested against its own idea of likeness. What
  holds under both measures does not come from the measure.
- **`masked_neural_mean`:** masked n-grams and the neural model with equal weight.
- **`char_svm_masked` on the books** (`configs/baselines/masked.yaml`).

## Alternatives considered
- **Wait for step 10,** as the plan allows: no answer until then, and nothing to
  say about which features the new corpus is worth collecting for.
- **Labels from a topic model or word lists:** the lists above were wrong for
  about one text in three, and topics tied to one author stay tied to that author.
- **Two authors who share topics** (Prokhasko and Vynnychuk write about war and
  about everyday life): possible, but it says something about one pair only.
- **Masking with context,** by the tags of the spaCy model: more exact for words
  with several readings, but it takes a language model per text. The dictionary
  gives the same answer every time and in milliseconds.

## Consequences
- **Every method depends on topic,** those without content words least. An accuracy
  measured on familiar topics must not be quoted for a case with a new one.
- **Which loses more, the neural model or plain n-grams, stays open:** the order
  depends on how topic is measured. The hypothesis of the plan is not confirmed.
- **N-grams without word stems are the readable feature to build on.** They cost
  nothing on mixed topics, lose less than plain n-grams and the neural model on new
  ones, and show no content words: what is left is function words, endings and
  punctuation. This answers the objection that a method recognized the topic,
  though endings and function words can still follow it a little. Proposed next: put them in
  place of plain n-grams in the readable base of step 6, and confirm it on the books
  of step 10.
- **StyloMetrix has no use for accuracy here either,** by the rule fixed above. It
  stays for its named features.
- **Learned weights do not protect against a new topic.** The hybrid learns them on
  training texts, where the neural model is best, and gives it nearly everything. Equal
  weights for masked n-grams and the neural model were better in `misleading` under both measures; this was tried after the first run.
- Limits: five authors, short texts, one chunk per text. Likeness is a matter of
  degree: the farthest texts are far, not on a certified other topic. Own
  texts chosen as far are also the author's least typical ones, so part of
  every loss is style. The test texts share training texts, so the intervals
  are somewhat too narrow. The masked n-grams were compared on test books
  that earlier steps had used.
- The columns are under copyright, so CI recomputes the tables from the
  predictions only, as in ADR 0027.

## Measured effect
558 columns: 555 give a chunk of 200 words, 547 one of 400. 1,102 test chunks,
75 training chunks each. Accuracy, likeness measured on words:

| Method | `known` | `random` | `new` | `misleading` | Loss, 95% interval | Errors that go to the closest author |
|---|---:|---:|---:|---:|---|---:|
| Char SVM | 0.971 | 0.925 | 0.764 | 0.577 | 0.348 (0.318 to 0.376) | 57% |
| Neural, logistic regression | 0.985 | 0.967 | 0.867 | 0.777 | 0.191 (0.167 to 0.215) | 54% |
| `hybrid_weighted` | 0.985 | 0.968 | 0.868 | 0.778 | 0.191 (0.167 to 0.215) | 55% |
| StyloMetrix | 0.863 | 0.842 | 0.754 | 0.717 | 0.125 (0.101 to 0.151) | 40% |
| StyloMetrix without names and numbers | 0.857 | 0.833 | 0.760 | 0.713 | 0.120 (0.095 to 0.143) | 39% |
| N-grams of grammatical tags | 0.948 | 0.909 | 0.843 | 0.798 | 0.112 (0.087 to 0.137) | 43% |
| **Masked n-grams** | 0.951 | 0.923 | 0.852 | **0.801** | 0.122 (0.098 to 0.145) | 43% |
| `hybrid_masked` (learned weights) | 0.985 | 0.966 | 0.867 | 0.779 | 0.188 (0.164 to 0.212) | 55% |
| `masked_neural_mean` (added later) | 0.992 | 0.974 | 0.897 | **0.838** | 0.136 (0.115 to 0.157) | 59% |

By chance 25% of the errors would go to the closest author.

- **The five comparisons** (p after Holm's correction):

  | Comparison | Difference | p | |
  |---|---|---:|---|
  | 1. Loss, neural minus char SVM | −0.157 (−0.187 to −0.126) | < 0.01 | **the opposite of the hypothesis** |
  | 2. Loss, neural minus StyloMetrix | +0.065 (0.032 to 0.100) | < 0.01 | confirmed |
  | 3. `misleading`, `hybrid_weighted` minus neural | +0.001 (0.000 to 0.003) | 1 | not confirmed |
  | 4. `misleading`, hybrid with minus without StyloMetrix | +0.001 (0.000 to 0.003) | 1 | not confirmed |
  | 5. `misleading`, masked minus plain n-grams | +0.224 (0.195 to 0.254) | < 0.01 | confirmed |

- **The check with likeness from the neural model.** The numbers are lower,
  because texts chosen as far by an embedding also differ in style:

  | Method | `random` | `misleading` | Loss |
  |---|---:|---:|---|
  | Char SVM | 0.925 | 0.482 | 0.443 (0.413 to 0.472) |
  | Neural | 0.967 | 0.333 | 0.634 (0.607 to 0.661) |
  | StyloMetrix | 0.842 | 0.494 | 0.348 (0.318 to 0.377) |
  | N-grams of grammatical tags | 0.909 | 0.601 | 0.309 (0.280 to 0.337) |
  | **Masked n-grams** | 0.923 | **0.617** | 0.306 (0.280 to 0.329) |
  | `masked_neural_mean` | 0.974 | 0.474 | 0.500 (0.471 to 0.527) |

  - Holds under both: masked n-grams lose less than plain ones and less than the neural
    model; the neural model loses more than StyloMetrix; the neural model does better
    in `misleading` together with masked n-grams than alone (+0.061 and +0.141).
  - Does not hold: comparison 1. Here the neural model loses 0.191 more than the
    char SVM (0.159 to 0.225).
- **Masking costs nothing on mixed topics:** 0.923 against 0.925 (difference −0.018 to
  0.014).
- **On unseen Ukrainian books** (`cross_book`, mean over the lengths):

  | Lengths | Char SVM | Masked n-grams | `hybrid_weighted` |
  |---|---:|---:|---:|
  | All 19: accuracy | 0.877 | 0.878 | 0.897 |
  | All 19: macro-F1 | 0.821 | 0.845 | 0.854 |
  | 100–600 words: accuracy | 0.824 | 0.793 | 0.854 |
  | 700–3000 words: accuracy | 0.935 | **0.973** | 0.945 |

  Overall there is no difference from the char SVM (Wilcoxon p = 0.83). The split by
  length was seen in the results and not predicted, and the long lengths have few test
  chunks, so it is a reason to test again in step 10, not a finding.
- **Authors differ:** in `misleading`, Vynnychuk is the hardest for every method
  (0.33 for the char SVM, 0.56 for masked n-grams) and Sodomora the easiest (0.97 and 0.98).
- **Cost:** 35 minutes for the main run and 5 for the check, on 4 CPUs. A repeated
  run gave identical predictions.
- **Cost of the change** (`se-quality acdca34..`): three new modules (masking, the run
  and its command) and one new test file. Outside them, 8 files in `authorship/`
  changed, no layer violation. Masked n-grams on the books took one entry in
  `models.METHODS`, plus a field for the languages a method works for.
