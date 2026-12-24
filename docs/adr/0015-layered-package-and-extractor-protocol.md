# 0015. Layered package, the Extractor protocol and one model registry

- **Status:** Accepted (2026-10-31)
- **Source:** NOTES.md §23; `authorship/`, `authorship/extractors/base.py`, `authorship/models.py`, `tests/test_architecture.py`, `tools/layers.py`
- **Quality attributes:** modifiability, modularity, testability

## Context
`experiment.py` had 1,251 lines, from chunking to the CLI. The other scripts
and the tests used about 50 of its names, many private, through
`import experiment as ex`; `baselines.py` had its own method table. Adding a
neural extractor (the hybrid method) would have meant copying the
StyloMetrix extraction loop.

## Decision
- The code becomes the `authorship` package, one module per layer, in
  dependency order: paths/seed/logs → corpus → preprocessing → extractors →
  cache → selection → splits → fusion → models → evaluation →
  interpretation/stats → plotting → config/run_record/tracking → runs. A
  module imports only its own and earlier layers; no module imports a
  script. `tests/test_architecture.py` enforces this, with the table in
  `tools/layers.py`.
- **`Extractor` protocol:** a spec (id, version, schema), jobs for the chunks
  missing from the cache, and a worker initializer. `cache.fill` runs any
  extractor's jobs in worker processes, saves and resumes.
- **One model registry** (`models.METHODS`): every classifier with its input
  (features, text or fusion blocks) and plot label.
- Scripts only parse the command line and call `authorship.runs`.

## Alternatives considered
- Keep one script per experiment: every new extractor or method would be
  copied into several scripts.

## Consequences
- A new extractor needs a spec and jobs; a new classifier is one registry
  entry. This claim is validated by plan step 3 (neural extractor).
- Known leftovers: Random Forest and the other methods still have separate
  runners, and plot labels live in the model registry (plan steps 2 and 13).

## Measured effect
Old and new code ran the same 15 commands: all 275 output files
byte-identical. 156 fast tests pass (46 new). Late fusion (ADR 0017) later
added a 180-line module with 10 files (+172/−38) changed outside it.
