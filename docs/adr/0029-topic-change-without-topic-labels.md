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
