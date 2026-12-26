# Changelog of plan steps

One entry per step of `docs/PLAN.md`, with its measured effect (see
`docs/quality-model.md`). The history before the plan (NOTES.md §9–§25)
moves here in step 14.

## 7 Topic change (2026-12-25)

**Targets:** validity, transparency. ADR 0029.

- `authorship topics count|run`: which topics the authors share, and what every
  method loses when its training texts are far from the test text in topic
  (`results/topics/`). The columns do not allow a test on labelled topics.
- `authorship/preprocessing/masking.py`: Ukrainian texts without the stems of
  content words, and as grammatical tags.
- `char_svm_masked`, a method for the books too (`configs/baselines/masked.yaml`).
- `stats.contrasts`: any weighted sum of accuracies with a paired interval.
- The five main comparisons were committed before the first run. A second measure of
  likeness and one combination were added after it and are marked so.
- 19 new test functions; one is slow and recomputes the tables from the predictions.

| Accuracy, 200 and 400 words | Mixed topics | Topic misleads | Loss |
|---|---:|---:|---:|
| Neural, logistic regression | 0.967 | 0.777 | 0.191 |
| Hybrid, weighted | 0.968 | 0.778 | 0.191 |
| Char SVM | 0.925 | 0.577 | 0.348 |
| Char SVM without word stems | 0.923 | 0.801 | 0.122 |
| StyloMetrix, logistic regression | 0.842 | 0.717 | 0.125 |

That neural models lose more than n-grams is not confirmed: with likeness measured by the
neural model itself the order turns round. That n-grams without stems lose less
than both holds either way.

**Footprint** (`se-quality acdca34..`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| code (3 new modules, 8 changed files) | 11 | +530 | −13 |
| tests | 3 | +212 | −3 |
| config | 3 | +36 | −0 |

| Metric | Before | After |
|---|---:|---:|
| Modules in `authorship/` | 56 | 59 |
| Fast tests | 369 | 396 |
| Layer violations | 0 | 0 |

## 6 Explainable decisions (2026-12-24)

**Targets:** transparency, validity. ADR 0028.

- `authorship/additive.py`: a fusion whose decision is a sum, so every n-gram,
  StyloMetrix feature and part of the text has an exact share in it. Three
  methods (`configs/baselines/readable.yaml`): `readable` (n-grams and
  StyloMetrix), `readable_gated` (the neural model corrects unsure decisions)
  and `readable_neural` (it corrects all of them).
- `authorship explain run`: what every decision rests on, with n-grams sorted
  into punctuation, function words, endings, stems and names; calibration;
  seven decisions written for a reader (`results/explain/examples.md`).
- `authorship explain removal`: whether the named words and sentences matter
  more than random ones.
- The comparisons and tests were written down and committed before the first run.
- The explanations found traces of editors in the corpus, to be removed in step 10.
- 18 new test functions; one is slow and ties the explanations to the committed
  predictions. The slow check of the hybrid now also reproduces `readable_gated`.

| Unseen books, mean over 19 lengths | Accuracy | Macro-F1 | Decisions without the neural model |
|---|---:|---:|---:|
| Hybrid, weighted | 0.897 | 0.854 | 0% |
| `readable_neural` | 0.888 | 0.838 | 0% |
| `readable_gated` | 0.883 | 0.824 | 70% |
| Char SVM | 0.877 | 0.821 | 100% |
| `readable` | 0.858 | 0.800 | 100% |

The price of the explanation is 0.016, more than the 0.01 accepted in advance.
Without the 10% of words that an explanation names, the answer changes in 31% of
the texts of 500 words; without random words of the same lengths, in 14%.

**Footprint** (`se-quality 5260d47..`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| code (6 new modules, 10 changed files) | 16 | +1181 | −30 |
| tests | 6 | +282 | −19 |
| config | 1 | +5 | −0 |

| Metric | Before | After |
|---|---:|---:|
| Modules in `authorship/` | 50 | 56 |
| Fast tests | 326 | 369 |
| Layer violations | 0 | 0 |

## 5 Texts the neural model has not seen (2026-12-24)

**Targets:** validity of the evaluation. ADR 0027.

- `authorship unseen collect|run|books` with `configs/unseen/columns.yaml`:
  magazine columns by five authors (a provisional choice), half published after
  the encoder's weights, half listed in its training corpus.
- `columns_manifest.json`: link, title, date and checksum of the 558 texts. The
  texts are copyrighted and stay local.
- `results/unseen/`: predictions, accuracy and macro-F1 on both halves, and how
  much each margin changes between them.
- 9 of our 22 Ukrainian books have a Wikisource page in that training corpus.
- 17 new test functions; two are slow, and one of them recomputes the committed
  tables from the predictions.

| Accuracy, 100–400 words | Read | Unseen |
|---|---:|---:|
| Neural, logistic regression | 0.963 | 0.966 |
| Hybrid, weighted | 0.965 | 0.966 |
| Char SVM | 0.940 | 0.956 |
| StyloMetrix, logistic regression | 0.837 | 0.864 |

The margin of the neural model over the char SVM changes by −0.014 (−0.035 to
0.008, p = 0.20), and by 0.000 with the four Zbruch authors. So a large
advantage from prior reading is ruled out for columns; a small one, or one that
exists only for well-known novels, is not.

**Footprint** (`se-quality 081c9cf..`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| code (4 new modules, 5 changed files) | 9 | +673 | −9 |
| tests | 3 | +232 | −6 |
| config (almost all the manifest of the texts) | 3 | +7866 | −0 |

| Metric | Before | After |
|---|---:|---:|
| Modules in `authorship/` | 46 | 50 |
| Fast tests | 298 | 326 |
| Layer violations | 0 | 0 |

## 4 Hybrid fusion (2026-12-23)

**Targets:** modifiability (M2), performance vs. accuracy, transparency.
ADR 0026.

- Five methods with the neural block: three strategies over all three blocks,
  and two that leave StyloMetrix or the n-grams out
  (`configs/baselines/hybrid.yaml`, `results/baselines/hybrid_*`).
- A method can read the vectors of more than one extractor
  (`Method.extractors`); the run record lists them.
- `authorship importance --method hybrid_weighted`: the weight of each block
  and the decisions that change without it.
- `authorship stats groups`: the dissertation's success criterion, per group
  of lengths.
- 7 new tests; one is slow and reproduces the committed hybrid results from
  the two caches.

| Unseen Ukrainian books, mean over 19 lengths | Accuracy | Macro-F1 |
|---|---:|---:|
| Char SVM (best before) | 0.877 | 0.821 |
| Neural, logistic regression | 0.872 | 0.824 |
| Hybrid, weighted | 0.897 | 0.854 |
| Hybrid without StyloMetrix | 0.897 | 0.851 |

The hybrid beats the char SVM (+0.021, p = 0.012). Not reached: the
success criterion (macro-F1 below the best block by 0.014 at 500–900 words
and by 0.004 at 1500–3000), and any gain from StyloMetrix.

**Footprint** (`se-quality 6335494..`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| code | 15 | +390 | −43 |
| tests | 6 | +140 | −11 |
| config | 2 | +10 | −0 |

46 modules before and after, 0 layer violations, 132 test functions (was 125).

**M2** (a new fusion block): no change in the fusion strategies, splits or
statistics. A block from a second extractor did need a pipeline change, once.

## Corpus correction: «Коні не винні» (2026-12-23)

**Targets:** validity of the Ukrainian results. NOTES §27, ADR 0004.

- `koni_ne_vynni` moved from Lesia Ukrainka to Kotsiubynskyi, who wrote it;
  `corpus_version` ce892d16d6669b10 → 5d56e7ff3e7c055c.
- StyloMetrix and neural vectors for the 280 new Ukrainian chunks; all splits,
  results, figures and statistics recomputed.
- A new feature-cache release for the new chunks.

| Mean UK accuracy | within before | within now | cross before | cross now |
|---|---:|---:|---:|---:|
| Char SVM | 0.970 | 0.977 | 0.856 | 0.877 |
| Neural, logistic regression | 0.961 | 0.967 | 0.826 | 0.872 |
| StyloMetrix, logistic regression | 0.847 | 0.885 | 0.718 | 0.724 |
| Weighted fusion of the first and last | 0.977 | 0.984 | 0.835 | 0.863 |

The char SVM no longer beats the neural model on unseen books (difference
−0.003, p = 0.76; was −0.029, p = 0.003). English results are byte-identical.

## 3 Neural extractor (2026-12-22)

**Targets:** modifiability (M1), performance efficiency; the first neural
result. ADR 0025.

- `authorship/extractors/neural.py`: mean-pooled chunk embeddings of the
  frozen Modern-LiBERTa encoder (Ukrainian), from files pinned by commit and
  SHA-256, without running the model repository's own code.
- `authorship/extractors/registry.py` and `--extractor` for `experiment` and
  `baselines`; results in `results/neural/`.
- Configs `configs/experiment/neural.yaml` (Random Forest) and
  `configs/baselines/neural.yaml` (logistic regression).
- Lock: 11 packages added (`transformers`, `sentencepiece`,
  `huggingface-hub` and what they need), click 8.3.3 → 8.4.2, idna 3.15 →
  3.18. `requirements.txt` now names the locked mlflow (3.18.0).
- Security: sqlparse 0.6.0 → 0.6.1 (CVE-2026-112307, published after the
  step; only MLflow uses it).
- `tests/test_neural.py` (7 tests with a stand-in encoder), 1 test of the
  separate results folder, and a slow test that reproduces the committed
  neural results from the cache.
- Release `features-2026-12-22-neural`: the neural cache next to the four
  unchanged StyloMetrix ones. `results/feature_cache.json` points to it, so CI
  reproduces the neural results too (6 tests).

**Footprint** (`se-quality d076057.. --module authorship/extractors/neural.py --module authorship/extractors/registry.py --module tests/test_neural.py`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| module (the extractor, the registry and their tests) | 3 | +358 | −0 |
| code | 6 | +48 | −12 |
| tests | 3 | +31 | −5 |
| config (mostly lock hashes) | 5 | +199 | −10 |
| **outside the new module** | **14** | **+278** | **−27** |

| Metric | Before | After |
|---|---:|---:|
| Extractors | 1 | 2 |
| Lines changed in `base.py`, `cache.py`, `splits.py`, `evaluation.py`, `stats.py` | | 0 |
| Mean UK cross_book accuracy, logistic regression | 0.718 (StyloMetrix) | 0.826 (neural) |
| Fast tests | 265 | 280 |
| Layer violations | 0 | 0 |

## 2 One classification pipeline (2026-12-22)

**Targets:** modifiability (M2), modularity, performance efficiency. ADR 0024.

- `authorship/runs/classification.py`: the one language × mode × length ×
  method loop, with feature selection, CSVs and run records.
  `runs/experiment.py` (extraction, then the Random Forest) and
  `runs/baselines.py` (every other method, then the figures) call it.
- `models.METHODS` is the only list of methods: `BASELINES`, `FUSIONS` and
  the names a config accepts are derived from it.
- `authorship baselines --features/--exclude-features/--tag`: ablations for
  every method that reads StyloMetrix features.
- `cache.fill` limits each extraction worker to its share of the CPUs; the
  README no longer asks for `OMP_NUM_THREADS`.
- Run records: every one names its `method` and `model`; `extraction` lists
  the thread limits.
- README: the CI section said the reproduction tests skip in CI; they have
  run there since step 1b.
- `tests/test_classification.py` (6 tests: both commands end to end on the
  tiny corpus), 2 test functions for the thread limit, 1 for the configs of
  `baselines`.

**Footprint** (`se-quality e71034d.. --module authorship/runs/classification.py --module tests/test_classification.py`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| module (the pipeline and its tests) | 2 | +306 | −0 |
| code | 8 | +181 | −281 |
| tests | 2 | +54 | −2 |
| **outside the new module** | **10** | **+235** | **−283** |

| Metric | Before | After |
|---|---:|---:|
| Copies of the classification loop | 2 | 1 |
| Edits to add a method | 4, in 2 files | 1 |
| Methods with feature-set ablations | 1 of 8 | 6 of 8 |
| Non-blank lines in the two run modules / the shared one | 245 / 0 | 77 / 169 |
| Extraction, 20 Ukrainian chunks, 4 workers on 4 CPUs (one run each) | 574.9 s | 30.4 s |
| Fast tests | 249 | 265 |
| Layer violations | 0 | 0 |

All 11 classification configs were rerun with the new code: the 78 CSVs and
the 3 method figures are byte-identical to the committed ones. The committed
run records are unchanged and get the new keys at the next recomputation.

CI run `51097744754`: 265 fast tests and 17 of 17 slow tests pass; coverage
67%. The audit job failed only on the pillow advisory of step 1b
(CVE-2026-137940), which was then accepted: it is a crash in `ImageMath`,
which nothing here calls, and pillow has no fixed release yet.

## 1b Feature cache as release assets (2026-12-22)

**Targets:** reproducibility (exact check in CI), setup time of a new
environment. ADR 0023.

- Release `features-2026-12-22`: the four StyloMetrix cache folders (EN/UK,
  raw/normalized) as `features-<language>-<extractor id>.tar.gz`, 4.1 MB.
- `results/feature_cache.json`: the release and each asset's size and SHA-256.
- `authorship cache fetch` / `authorship cache pack`
  (`authorship/runs/feature_cache.py`, `authorship/cli/cache.py`): verified
  download, byte-reproducible archives; `tests/test_feature_cache.py`
  (9 tests: reproducible packing, refusal of unexpected archive members,
  checksum check, https only).
- CI fetches the cache before the slow tests, so the exact reproduction of the
  committed results runs on every push.

**Footprint** (`se-quality a526ff4.. --module authorship/runs/feature_cache.py --module authorship/cli/cache.py --module tests/test_feature_cache.py`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| module (the two modules and their tests) | 3 | +304 | −0 |
| code (`authorship/cli/__init__.py`) | 1 | +4 | −2 |
| tests (`test_cli.py`: commands without a script) | 1 | +6 | −2 |
| config (CI) | 1 | +8 | −3 |
| **outside the new module** | **3** | **+18** | **−7** |

| Metric | Before | After |
|---|---:|---:|
| Time to a working cache in a new environment | about 5 h (CPU) | seconds (4.1 MB download) |
| Reproduction tests run in CI | 0 of 12 (skipped) | 12 of 12 |
| Fast tests | 237 | 249 |
| Layer violations | 0 | 0 |

CI run `51066978947`: 249 fast tests and 17 of 17 slow tests pass, the
reproduction tests on the fetched cache included; coverage 61.6%. The audit
job fails on a pillow advisory published after step 0.4a (no fix released
yet), unrelated to this step.

## 1a Reference environment: Docker, linux/amd64 (2026-12-22)

**Targets:** reproducibility, validity of the evaluation. ADR 0022.

- `Dockerfile`, `.dockerignore`: the lock on Linux with the CPU torch, and the
  `authorship` command as an editable install of the mounted project.
- Every committed result recomputed in it: the feature cache, RF (raw and
  normalized), the baselines and fusion, the six UK feature sets,
  importance, the 26 statistics records and the plots.
- `tools/compare_runs.py` (with a test): predictions at a git revision vs.
  the working tree, per file and language, with McNemar.
- `tests/test_config.py`: run records may set `--workers` and `--device`.
- README: a Docker section; RF EN cross_book 0.701 → 0.699. NOTES.md §26.

| Metric | Mac (`51d1e3d`) | Docker linux/amd64 |
|---|---:|---:|
| Slow reproduction tests passing here | 11 of 17 | 17 of 17 |
| Predictions identical to the Mac (all but RF) | | 100% |
| RF predictions identical to the Mac | | 99.3–99.8% per file |
| RF on the same vectors, linux/arm64 vs. Mac | | 100% (7,093 chunks) |
| p-values crossing 0.05 (of 1,443) | | 3, single lengths |
| Full StyloMetrix extraction, both corpora, raw + normalized | Apple GPU | 4 h 50 min, CPU |

## 1 Installable package, one CLI (2026-12-21)

**Targets:** installability and usability (U2), modularity. ADR 0021.

- `authorship/cli/`: the code of the eight scripts, one module per command,
  as a new top layer; `authorship <command>` dispatches to them.
- The scripts in the project folder are now shims calling the same `main`;
  run records still name a run by its script.
- `pyproject.toml`: setuptools build, `authorship` entry point,
  dependencies read from `requirements.txt`. Install: the lock, then
  `pip install --no-deps -e .`.
- `tests/test_cli.py` (27 tests, plus 9 new layer checks, one per new
  module); `test_config.py` and `test_tracking.py` import the parsers from
  `authorship.cli`.
- CI installs the package and diffs `authorship experiment --list-features`
  against `python experiment.py --list-features`.

**Footprint** (`se-quality 48d74b9..3ff4a4b --module authorship/cli --module tests/test_cli.py`):

| Where | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| module (`authorship/cli/`, `tests/test_cli.py`) | 10 | +660 | −0 |
| code (the eight scripts → shims, layers, package docstring) | 10 | +38 | −510 |
| tests | 2 | +5 | −7 |
| config (`pyproject.toml`, CI, `.gitignore`) | 3 | +35 | −0 |
| **outside the new module** | **15** | **+78** | **−517** |

About 470 of the module's lines were moved from the scripts, not written:
the scripts stay at their paths as shims, so git sees a rewrite rather than
a move, and so does `se-quality`.

| Metric | Before | After |
|---|---:|---:|
| Entry points | 8 scripts | 1 command (+ 8 shims) |
| Non-blank lines in entry scripts | 462 | 64 |
| Modules in `authorship/` | 32 | 41 |
| Layer violations | 0 | 0 |
| Fast tests / coverage | 200 / 58.1% | 236 / 60.9% |
| Installable with pip | no | yes (editable) |

CI run `50801447743`: all checks and the audit pass; 5 slow tests pass.

## 0.4a Security update (2026-12-21)

**Targets:** security. ADR 0020.

- `requirements.lock`: filelock 4.3.0, soupsieve 4.0, mlflow (with skinny and
  tracing) 3.18.0, new python-multipart 0.0.37. `requirements-dev.lock`:
  filelock 4.3.0. Every other package keeps its version and hashes.
- Python ≥ 3.11.5 (soupsieve 4).
- The new setuptools advisory is accepted until the torch upgrade (step 9).
- CI also runs the slow tests now.

| Metric | Before | After |
|---|---|---|
| Unaccepted audit findings | 36 | 0 |
| Accepted advisories | 3 (scikit-learn, setuptools, torch) | 4 (+1 setuptools) |
| Slow tests run in CI | 0 | 5 pass, 12 skip (no feature cache) |
| Fast tests / coverage | 200 / 58.1% | 200 / 58.1% |

The downloader's HTML extraction gives byte-identical text on two Ukrainian
Wikisource pages with the old and new soupsieve.

## 0.4 CI and repo hygiene (2026-12-21)

**Targets:** testability, reproducibility, security. ADR 0019.

- `.github/workflows/ci.yml`: job **checks** (locked install with CPU torch,
  ruff, mypy, fast tests with coverage, `se-quality` report in the job
  summary) and job **audit** (pip-audit of both locks against
  `.github/pip-audit-accepted.txt`).
- `tools/lock_filter.py` (+ a test): drops torch from the lock for CI.
- `pytest-cov` 7.1.0 added to the dev lock (with coverage 7.18.0); no other
  pin changed.
- `LICENSE` (MIT), `CITATION.cff`, and a README that opens with the
  Ukrainian system, a results table, the method figure and the docs index.

**Measured** (first CI run, same code as the baseline):

| Metric | Before | After |
|---|---|---|
| Fast tests run in CI | 0 | 200 passed (21 s) |
| Line coverage of `authorship/` | not measured | 58.1% |
| Clean build from the lock proven | no | yes (2 min 8 s) |
| Unaccepted audit findings | not checked since 2026-10-31 | 36 (filelock 30, soupsieve 4, mlflow 1, setuptools 1) |

The audit job fails until those 36 are fixed or accepted with a reason.

## 0.3 Retroactive ADRs (2026-12-21)

**Targets:** analysability; the decision record the thesis reports from.

- `docs/adr/`: 18 Architecture Decision Records reconstructed from NOTES.md
  §6 and §9–§25, each with context, decision, alternatives, consequences and
  the measured effect NOTES.md recorded. From chunk sampling and the two
  evaluation modes to the versioned cache, saved splits, run records, the
  layered package with the `Extractor` protocol, MLflow and late fusion.
- `docs/adr/README.md`: index, and a matrix of decisions against quality
  attributes. `0000-template.md` for new records.
- `docs/quality-model.md`: adds validity of the evaluation (closest to
  functional correctness), which several decisions exist to protect.

Every number in the ADRs is taken from the NOTES.md section each one cites.
No code changed, so the architecture metrics are unchanged.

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
