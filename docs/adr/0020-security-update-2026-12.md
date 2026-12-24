# 0020. Fix new dependency advisories with the smallest lock change

- **Status:** Accepted (2026-12-21)
- **Source:** plan step 0.4 follow-up; `requirements.lock`, `requirements-dev.lock`, `.github/pip-audit-accepted.txt`
- **Quality attributes:** security, reproducibility

## Context
The first CI audit (ADR 0019) found 36 advisories published since the last
audit on 2026-10-31: filelock 4.2.1 (30), soupsieve 2.9 (4), mlflow 3.17.2
(1) and setuptools 81 (1). Upgrading packages can change results, which the
dissertation must be able to reproduce.

## Decision
Raise only the affected packages to their first fixed versions, as in
NOTES.md §21, by recompiling the lock from its own pins with those versions
changed:
- filelock 4.2.1 → 4.3.0; soupsieve 2.9 → 4.0; mlflow, mlflow-skinny and
  mlflow-tracing 3.17.2 → 3.18.0, plus its new dependency python-multipart
  0.0.37. In the dev lock, only filelock changes.
- soupsieve 4 requires Python 3.11.5 or newer, so `requires-python` becomes
  `>=3.11.5,<3.12`.
- The new setuptools advisory (fixed in 84.1.0) cannot be fixed while torch
  2.11 requires setuptools < 82. It is accepted with that reason until the
  torch upgrade in plan step 9.

## Alternatives considered
- Upgrade everything to the latest versions: would also move spaCy, torch,
  scikit-learn and numpy, and so the results. That is plan step 9, with its
  own reproduction check.
- Accept all 36: filelock and soupsieve have fixes that cost nothing.

## Consequences
- None of the changed packages takes part in feature extraction or
  classification, so the extractor version ids and the results stay valid.
- soupsieve is used by the corpus downloader (BeautifulSoup selectors);
  mlflow by `tracking.py`. Both were checked (below).

## Measured effect
- Audit: 36 open advisories → 0; 4 accepted advisories (scikit-learn 1.4.2,
  setuptools 81 ×2, torch 2.11; pip-audit reports them as 6 ignored rows).
- Lock diff: exactly the five packages above changed and one was added; every
  other package keeps the same version and the same hashes.
- Downloader: `_extract_prose` on two Ukrainian Wikisource pages
  (Кайдашева сім'я, Лісова пісня) gives byte-identical text with soupsieve
  2.9 and 4.0.
- CI run `50787532262`: 200 fast tests pass, coverage 58.1% (unchanged); the
  slow tests now run in CI as well: 5 pass (book-slice parses in both
  languages, MLflow logging with telemetry off), 12 skip for lack of the
  feature cache.
