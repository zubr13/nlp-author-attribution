# 0007. Feature importance per StyloMetrix group on unseen books

- **Status:** Accepted (2026-10-30)
- **Source:** NOTES.md §14; `authorship/interpretation.py`
- **Quality attributes:** transparency (explainability of results)

## Context
Single-feature permutation importance was at most 0.008: correlated
features cover for each other. Impurity importance ranked READABILITY's
`FKGL` second in Ukrainian, though shuffling the whole group costs about 0.

## Decision
Importance is measured per StyloMetrix group, on cross_book rounds (books
unseen in training), at all 19 lengths, three ways: accuracy drop when the
group is shuffled, the group alone, and the model without it. Impurity
rankings are used only to order an add-features curve, not as a result.

## Alternatives considered
- Per-feature permutation importance: near zero everywhere.
- Impurity importance: biased toward continuous, duplicated features.

## Consequences
- Statements are about groups (Lexical, Grammar…), matching how StyloMetrix
  documents its features and how the tool will explain a decision (plan
  step 13).

## Measured effect
Ukrainian: Lexical (drop 0.143) and Grammar (0.121) carry the model; Grammar
is the only group whose removal clearly hurts (0.581 vs. 0.642);
PartOfSpeech, Syntactic and READABILITY are redundant. A full run takes
about 19 minutes.
