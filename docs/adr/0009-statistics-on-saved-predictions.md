# 0009. Statistics computed from saved predictions only

- **Status:** Accepted (2026-10-30)
- **Source:** NOTES.md §16; `authorship/stats.py`, `stats.py`
- **Quality attributes:** performance efficiency, modifiability, validity

## Context
Differences between methods, feature sets and languages are often a few
points with 3–4 cross_book rounds; they need intervals and tests. Retraining
for every analysis would take hours.

## Decision
Every run saves the predicted author of every test chunk
(`predictions*.csv`, keyed by chunk hash). `stats.py` works on these files
only: bootstrap intervals (books resampled within each author, 2,000 times),
McNemar per length with Holm correction, Wilcoxon over lengths, and
Friedman with Nemenyi critical differences. Nemenyi uses
`scipy.stats.studentized_range` instead of `scikit-posthocs`, avoiding its
statsmodels and seaborn dependencies.

## Alternatives considered
- Mean ± std over rounds only: hides author-level failures.

## Consequences
- Any two runs on the same splits can be compared chunk by chunk, in
  seconds; new methods need no change to `stats.py`.
- Macro-F1 exposed the weakest Ukrainian author (below).

## Measured effect
Own metric code equals scikit-learn on every group; Nemenyi q values equal
Demšar (2006). Findings it enabled: Lesia Ukrainka's cross_book recall is
0.11 at 1,250–3,000 words (verse drama, little text); the +0.033 gain from
dropping PartOfSpeech was noise (Wilcoxon p = 0.59).
