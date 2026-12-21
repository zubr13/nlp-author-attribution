# 0008. A run record next to every output

- **Status:** Accepted (2026-10-30)
- **Source:** NOTES.md §15, §22; `authorship/run_record.py`
- **Quality attributes:** reproducibility, traceability, security (privacy)

## Context
A CSV alone cannot say which code, corpus, extractor or packages produced
it, or whether rows were silently dropped.

## Decision
Every script writes a JSON record next to its outputs: git commit with dirty
state (changed files, a hash of `git diff HEAD`, hashes of untracked `.py`
files), `corpus_version` and manifest check, extractor versions, settings
and split parameters, the config file and its SHA-256, every installed
package, Python and platform, per-length NaN reports, argv, times and
outputs. Git runs without a shell, by absolute path, with a timeout. Paths
are relative to the project; the record holds no user or host names.

## Alternatives considered
- Logs only: not machine-readable, and lost.
- An experiment tracker as the only store: ties results to a service
  (see ADR 0016).

## Consequences
- Every committed result is traceable to its inputs; MLflow indexes records
  without needing anything else.
- A record from uncommitted code says so explicitly.

## Measured effect
The record made data quality visible: 0 of 3,688 UK and 0 of 3,800 EN
vectors have a NaN, so no result dropped samples (§15).
