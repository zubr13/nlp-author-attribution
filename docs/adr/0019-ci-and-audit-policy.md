# 0019. Continuous integration, with the dependency audit as a separate gate

- **Status:** Accepted (2026-12-21)
- **Source:** plan step 0.4; `.github/workflows/ci.yml`, `.github/pip-audit-accepted.txt`, `tools/lock_filter.py`
- **Quality attributes:** testability, reproducibility, security

## Context
The checks (ruff, mypy, fast tests, pip-audit) existed but ran only on the
developer's machine, so nothing proved that a fresh clone builds from the
lock, and nothing measured coverage. The repository is now public. The
locked torch wheel is the CUDA build on Linux and needs NVIDIA libraries the
lock does not contain.

## Decision
- GitHub Actions on every push to `main` and every pull request.
- Job **checks:** install the hash-pinned lock (ADR 0013) with torch swapped
  for the CPU build of the same version (`tools/lock_filter.py` drops it from
  the lock; the PyTorch CPU index supplies it), then ruff, mypy, fast tests
  with coverage, and the `se-quality` report of the pushed commits in the job
  summary.
- Job **audit:** pip-audit of both locks, ignoring only the IDs in
  `.github/pip-audit-accepted.txt`, each with a reason. A separate job, so a
  new advisory is visible without hiding whether the code is sound.
- Slow tests run too (spaCy models, MLflow). The one that compares the
  cached vectors with the committed results needs the feature cache, which
  is not in git, so it skips in CI and runs locally.

## Alternatives considered
- One job: a new advisory would turn every commit red and hide real test
  failures.
- Ignoring all known advisories: new ones would pass silently.
- Installing the CUDA torch wheel with its NVIDIA packages: several GB per
  run, for tests that never use a GPU.

## Consequences
- The torch wheel in CI is not hash-checked (it comes from another index);
  all other packages are.
- Every push documents its own `se-quality` numbers.

## Measured effect
First run (`50786213469`): checks pass in 2 min 8 s; 200 fast tests in 21 s;
line coverage of `authorship/` 58.1% (first measurement). The audit job
failed on purpose: 36 advisories published since the last audit (October
2026) in filelock (30), soupsieve (4), mlflow (1) and setuptools (1), none
of them accepted.
