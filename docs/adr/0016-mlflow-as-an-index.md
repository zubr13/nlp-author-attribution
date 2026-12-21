# 0016. MLflow as an index over run records, not the source of truth

- **Status:** Accepted (2026-10-31)
- **Source:** NOTES.md §24; `authorship/tracking.py`, `track.py`
- **Quality attributes:** usability (comparing runs), reproducibility, security

## Context
Comparing dozens of runs (methods, feature sets, normalized texts) across 19
lengths needs search and charts. Results must still live in plain files in
git.

## Decision
MLflow (local SQLite in `results/mlflow/`, not in git) indexes the run
records. One adapter, `tracking.py`, turns a record into an MLflow run, with
accuracy by length as a step metric so a run's chart is its length curve.
`track.py sync` logs every record not yet logged (by SHA-256), so the index
can be rebuilt any time. If logging fails, the results are already written.
`tracking` is the only module that imports MLflow (enforced by a test);
telemetry is turned off before MLflow is imported, and the UI binds to
127.0.0.1.

## Alternatives considered
- MLflow as the primary store: results would depend on a database outside
  git.
- No tracker: comparing curves by hand.

## Consequences
- The tracker can be replaced without touching results; the model registry
  (plan step 11) goes through the same adapter.

## Measured effect
`sync` logged the 50 existing records in about 7 s; deleting the database and
syncing again gives the same index. MLflow added 52 packages without
changing any pinned one, and no new `pip-audit` finding.
