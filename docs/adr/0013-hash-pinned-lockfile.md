# 0013. Hash-pinned lockfile and minimal dependencies

- **Status:** Accepted (2026-10-31)
- **Source:** NOTES.md §21, §4; `requirements.txt`, `requirements.lock`, `requirements-dev.lock`
- **Quality attributes:** reproducibility, security

## Context
StyloMetrix 0.1.9.1 declares `spacy==3.7.2` and a Polish analyzer, and the
Ukrainian model declares `transformers` and an old `protobuf`; none of them
is used. `pip-audit` found High and Critical advisories in ten packages.

## Decision
- `requirements.lock` pins all 88 runtime packages with hashes, including
  StyloMetrix and both spaCy models by URL and sha256, installed with
  `pip install --no-deps --require-hashes`.
- `spacy[transformers]` is replaced by `spacy-curated-transformers`, which
  both models actually use, removing transformers, tokenizers, protobuf and
  others.
- Dev tools live in `requirements-dev.lock`, compiled with
  `-c requirements.lock`, so they cannot change a runtime package.
- Remaining findings are accepted only with a reason.

## Alternatives considered
- Ranges in `requirements.txt` only: results drift with new releases.
- Upgrading scikit-learn to fix its advisory: could change the Random Forest
  results (revisited in plan step 6).

## Consequences
- `--no-deps` is required, and `pip check` lists four expected conflicts.
- Python is pinned to 3.11.

## Measured effect
All High and Critical advisories removed; 3 medium or low accepted
(scikit-learn 1.4.2, setuptools 81, torch 2.11). Before and after: all six
vector stores, a fresh parse per language, and every prediction at L=1000
identical.
