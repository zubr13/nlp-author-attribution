# 0006. Feature selection on cached vectors

- **Status:** Accepted (2026-10-29)
- **Source:** NOTES.md §13; `authorship/selection.py`
- **Quality attributes:** performance efficiency, modifiability

## Context
Ablations ("Ukrainian without PartOfSpeech", "only Grammar") are central to
explaining which stylometric groups carry the author signal.

## Decision
`--features` / `--exclude-features` (StyloMetrix group names or feature
codes) select columns of the cached vectors after extraction. A selection
requires `--tag` and writes to `results/feature_sets/<tag>/` with a
`feature_set.json` of the resolved codes, so full-feature results are never
overwritten.

## Alternatives considered
- Separate extractor configurations per subset: a re-extraction per
  ablation, and a new cache version each time.

## Consequences
- Ablations cost seconds. Group names differ by language, so a name missing
  in one language is ignored there.
- Today only the Random Forest pipeline supports selection; plan step 2
  extends it to every method.

## Measured effect
Selecting all five UK groups reproduces `ukrainian*.csv` exactly. Six UK
feature sets are committed (`uk_no_pos`, `uk_only_<group>`).
