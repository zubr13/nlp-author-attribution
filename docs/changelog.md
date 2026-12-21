# Changelog of plan steps

One entry per step of `docs/PLAN.md`, with its measured effect (see
`docs/quality-model.md`). The history before the plan (NOTES.md §9–§25)
moves here in step 5.

## 0.2 `se-quality` tool (2026-12-21)

**Targets:** measurement of modifiability, modularity and testability.

- `tools/se_quality.py` reports a change's footprint (lines in the new module
  against code, tests and config outside it) and the architecture at both
  ends of the range, read from git without a checkout: modules, lines,
  internal import edges, layer violations, modules with no layer, entry
  scripts, test functions, and `"en"`/`"uk"` literals. `--tests` adds
  collected tests and coverage when the environment is installed.
- `tools/layers.py` now holds the layer table and import parsing, shared with
  `tests/test_architecture.py` (same checks, 46 lines shorter), so the test
  and the report cannot disagree.
- `tests/test_se_quality.py`: 8 tests on a temporary git repository.

**Footprint** (`python tools/se_quality.py 39dc153.. --module tools/... --module tests/test_se_quality.py`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| module (tool, layers, tests) | 4 | +505 | −0 |
| tests (`test_architecture.py`) | 1 | +10 | −46 |
| config (`pyproject.toml`: mypy `files`) | 1 | +1 | −1 |
| docs | 3 | +27 | −8 |
| **outside the new module** | **2** | **+11** | **−47** |

**Architecture:** unchanged (32 modules, 93 import edges, 0 layer
violations); test functions 85 → 93.

**Corrections to the baseline:** the tool's counts replace the hand counts
from step 0.1: 32 modules (not 33; the package `__init__.py` is not a
module), 93 distinct import edges (86 was import statements), and 49
`"en"`/`"uk"` literals (29 was lines found by grep).

**Checks:** ruff and mypy clean; `tests/test_se_quality.py` and
`tests/test_architecture.py` pass (50 tests) on Python 3.11. The full
fast suite and coverage need the project's environment; they run in CI
from step 0.4.

## 0.1 Quality model (2026-12-21)

`docs/quality-model.md`: the attributes (ISO/IEC 25010, plus
reproducibility and ISO/IEC 25059 transparency), a scenario and metric for
each, and the baseline at `6487475`. `docs/PLAN.md`: the approved plan.
