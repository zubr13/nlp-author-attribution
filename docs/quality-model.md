# Quality model

What "better" means for this system, and how each plan step
(`docs/PLAN.md`) is measured. The thesis reports every engineering decision as
**decision → quality attribute → metric before and after**; this file fixes
the attributes, the scenarios that make them concrete, the metrics and the
baseline they are compared against.

The system is research ML software whose end product is an authorship-
attribution tool for **Ukrainian** texts (English is a comparison corpus). The
attributes follow ISO/IEC 25010:2023, with three additions:

- **Reproducibility.** Not a 25010 characteristic, but central to research
  software: a result that cannot be regenerated from code, data and
  configuration cannot be cited.
- **Transparency.** From ISO/IEC 25059 (quality of AI systems): the tool must
  show why it chose an author, not just which author.
- **Validity of the evaluation.** That a measured accuracy means what it
  claims; closest to 25010's functional correctness.

**Baseline:** commit `6487475` (2026-12-21), before any plan step. The
structural numbers come from `python tools/se_quality.py 6487475..HEAD`. Values
marked *measured in CI* need the full environment, which this baseline
machine does not have. Step 0.4 measures them first.

## Attributes, scenarios and metrics

Each scenario follows the usual form: a stimulus arrives at an artifact, and
the response is judged by a measure.

### 1. Maintainability: modifiability

| | |
|---|---|
| **Scenario M1** | A researcher adds a new feature extractor (e.g. neural embeddings) to the system. The cache, worker processes, resuming, splits, evaluation and statistics work for it without changes. |
| **Scenario M2** | A researcher adds a new classifier or fusion block. It runs in every mode, length and feature-set ablation, and gets run records and MLflow logging. |
| **Scenario M3** | A researcher adds another corpus (more Ukrainian authors, or another author set for comparison). |
| **Metric** | Files and lines changed **outside** the new module(s) (`tools/se_quality.py`, step 0.2). Lower is better; the ideal is a registry entry. |

Baseline:

- M1: not yet exercised by a second extractor. The `Extractor` protocol
  (`authorship/extractors/base.py`) is the design claim to validate in step 3.
  After step 3 (ADR 0025): the neural extractor changed nothing in the
  protocol, cache, splits, evaluation or statistics. The commands named
  StyloMetrix directly, which cost +48 / −12 lines in 6 files, once; the next
  extractor is a module and one entry in `extractors/registry.py`.
- M2: late fusion (NOTES §25) added a 180-line module, and outside it changed
  10 files (+172 / −38 lines). A plain new classifier is one
  `models.METHODS` entry, but the Random Forest runs through a separate
  pipeline (`runs/experiment.py`) from every other method
  (`runs/baselines.py`), so feature-set ablations exist for the Random
  Forest only. After step 2 (ADR 0024): one pipeline
  (`runs/classification.py`); a new classifier is one edit instead of four,
  and ablations work for every method that reads features (6 of 8).
  A third fusion block from a second extractor (ADR 0026) left the fusion
  strategies, splits and existing statistics as they were, but the pipeline
  had to learn to load more than one extractor's vectors.
  A test on other texts with splits of its own (ADR 0027) used the extractors,
  cache, models and evaluation without changes.
- M3: the language codes `"en"`/`"uk"` appear as string literals 49 times
  in 13 files, and the corpora are hard-coded in `authorship/corpus/__init__.py`
  and `corpus/books.py`.

### 2. Maintainability: modularity and analysability

| | |
|---|---|
| **Scenario** | A developer changes one layer (e.g. the cache) and needs to know what can break. |
| **Metric** | Layer violations (must stay 0, enforced by `tests/test_architecture.py`); modules; non-blank lines; internal import edges (distinct module → module imports); duplicated pipelines. |

Baseline: 0 layer violations, 32 modules in `authorship/` (not counting
the package's `__init__.py`), 3,801 non-blank lines, 93 internal import edges, plus 8 entry scripts (462 lines) that
each build their own argument parser. There are 2 parallel classification
pipelines. After step 2 (ADR 0024): 1 pipeline, 0 layer violations, 44
modules, 4,503 non-blank lines, 135 import edges. After step 3: 46 modules,
4,723 lines, 145 edges, still 0 layer violations.

### 3. Maintainability: testability

| | |
|---|---|
| **Scenario** | A change is made; the developer learns within seconds whether results or architecture broke. |
| **Metric** | Fast tests (count, runtime); slow tests; line coverage of `authorship/`; whether a fixed-seed regression test exists; tests run in CI. |

Baseline: 12 test files, 85 test functions (191 fast tests after
parametrization, 17 slow, per NOTES §25). The fast suite runs in a few
seconds on a synthetic 3-author corpus. A fixed-seed regression test exists,
and a slow test reproduces the committed results at lengths 100, 1000 and
3000. CI: none at the baseline.

First CI measurement (step 0.4, same code as the baseline): 200 fast tests
pass in 21 s; line coverage of `authorship/` is **58.1%**. After step 1: 236
fast tests, 60.9%. After step 2: 265 fast tests, 67.5% (measured in the
step's own environment, not in CI). After step 3: 280 fast and 23 slow tests.

### 4. Reproducibility

| | |
|---|---|
| **Scenario** | A reader of the thesis reruns a published result from its config on a fresh clone. |
| **Metric** | The regenerated CSVs are byte-identical to the committed ones; every output has a run record naming the commit, corpus version, extractor version, configuration and package versions; dependencies are pinned with hashes. |

Baseline: satisfied for every committed result. There is one YAML config per
result (`configs/`), run records (`authorship/run_record.py`), hash-pinned
`requirements.lock`, saved splits, and a versioned feature cache. Gap: the
environment pins Python 3.11 exactly, and there is no CI that proves the
rebuild on a clean machine.

After step 1a (ADR 0022): the reference environment is the Docker image on
linux/amd64, and every result was recomputed there; `pytest -m slow` passes
(17 of 17). Across architectures every method but the Random Forest is
byte-identical; the Random Forest differs in 0.2–0.7% of its predictions (190 of 41,570),
not significantly (`tools/compare_runs.py`).

After step 1b (ADR 0023): the feature cache is a checksummed release asset,
and CI fetches it and reproduces the committed results exactly on every
push, closing the gap above.

After step 5 (ADR 0027) there is one exception: the results in
`results/unseen/` (and, after step 7, `results/topics/`) rest on copyrighted texts that are not published. CI
recomputes their tables from the committed predictions, and the manifest has the
link and checksum of every text, but the predictions themselves can only be
repeated by collecting the texts again.

### 5. Performance efficiency

| | |
|---|---|
| **Scenario** | The Ukrainian corpus grows (step 10), or a new extractor is added (step 3). Full feature extraction must stay practical on one laptop. |
| **Metric** | Extraction wall time per language; throughput (chunks/s); peak memory per worker; and, from step 3, time and memory per extractor against the accuracy it adds. |

Baseline (NOTES §19–20, Apple Silicon): Ukrainian full extraction takes about
5 min raw / 4.5 min normalized (English: 17 min). Parsing each book once gives
a 3.5× speed-up on Ukrainian (927 chunks: 282 s → 80 s). A CPU worker peaks at
about 3 GB of memory.

After step 2 (ADR 0024): each worker is limited to its share of the CPUs.
With 4 workers on a 4-CPU cloud machine, 20 Ukrainian 500-word chunks went
from 575 s to 30 s (one run each), with identical vectors.

After step 3 (ADR 0025), on the same kind of machine with 2 workers: the
neural extractor takes 1 h 36 min for the 3,365 Ukrainian chunks
(0.6 chunks/s, 2.6 GB per worker while running).

### 6. Security

| | |
|---|---|
| **Scenario** | A dependency gets a published vulnerability. |
| **Metric** | Open `pip-audit` findings and their severity; each accepted one is documented with a reason. |

Baseline: 3 accepted findings of medium or low severity (scikit-learn 1.4.2,
setuptools 81, torch 2.11), documented in the README. The first CI audit
(step 0.4) found **36 newer, unaccepted advisories** in filelock (30),
soupsieve (4), mlflow (1) and setuptools (1); the security update after it
(ADR 0020) brought that to **0**, with 4 accepted advisories in 3 packages. Configs are read with
`yaml.safe_load` and limited to 64 KB, and ruff's bandit rules are on.

### 7. Usability and installability

| | |
|---|---|
| **Scenario U1** | A user with a Ukrainian text wants to know its likely author. |
| **Scenario U2** | A new developer installs the system and runs one experiment. |
| **Metric** | U1: commands or steps from a raw text file to a ranked author list (target: one command). U2: commands from clone to first result; whether `pip install` works. |

Baseline: U1 is not possible, because no model is saved and there is no
attribution command. U2: create a venv, install the lock with `--no-deps`, run
`download_corpus.py`, then a script. The project is not installable as a
package (`pyproject.toml` has no build system or dependencies).

After step 1: the lock, then `pip install --no-deps -e .`; every step is
`authorship <command>` (`authorship --help` lists them), and the old scripts
still work.

### 8. Transparency (ISO/IEC 25059)

| | |
|---|---|
| **Scenario** | The tool attributes a text; the user asks why. |
| **Metric** | The tool's output names the features that drove the decision (n-grams and stylometric features, in Ukrainian), and the share of the neural model in it. From step 6: the share of decisions that rest on readable features, and how much more a decision weakens when the named features are removed than when random ones are. |

Baseline: group importance exists for research runs
(`authorship/interpretation.py`, `feature_importance.py`) but is not
available for a single text. After step 6 (ADR 0028) it is, for the `readable`
methods: 70% of the decisions rest on readable features alone. Without the words an explanation
names, the lead over the second author falls by 1.61 (log-odds), without random
ones by 0.17.
The names of the StyloMetrix features are still English, and
the command for a new text comes with step 16.

### 9. Validity of the evaluation (functional correctness)

| | |
|---|---|
| **Scenario** | A reviewer asks whether a reported accuracy could come from leakage (the same text in train and test), from editions' typography, or from chance. |
| **Metric** | Leakage controls in place (cross_book mode, overlap exclusion); paired tests over identical splits; intervals on every reported number. |

Baseline: cross_book holds out whole books, reprinted text is excluded (143
UK test chunks), normalization tests the typography concern, and every
comparison uses saved splits with McNemar, Wilcoxon and Friedman tests
(ADRs 0002, 0005, 0009, 0010).

After step 7 (ADR 0029): a reviewer can also ask whether a method recognizes the
topic and not the author. Every method is tested with training texts close to
the test text in topic and far from it, with the same amount of training text.

## Which plan step targets which attribute

| Step | Main attributes |
| ---- | --------------- |
| 0.2 `se-quality` tool | measurement of 1–3 |
| 0.3 ADRs | analysability (decisions recorded with their effect) |
| 0.4 CI | testability, reproducibility, security |
| 1 Installable package, one CLI | installability, usability (U2) |
| 2 One classification pipeline | modifiability (M2), modularity |
| 3 Neural extractor | modifiability (M1), performance |
| 4 Hybrid fusion | modifiability (M2), performance vs. accuracy |
| 5 Check on texts the neural model has not seen | (method) |
| 6 Explainable decisions | transparency, validity |
| 7 Topic change | validity |
| 8 Ukrainian-specific features | modifiability (M1), (method) |
| 9 Dependency refresh | security vs. reproducibility |
| 10 Ukrainian corpus growth | (method) and performance at scale |
| 11 Strength of evidence for investigations | validity, transparency |
| 12 Language registry | modifiability (M3) |
| 13 Presentation separated from models | modularity |
| 14 Docs split | analysability |
| 15 Model registry | reproducibility, traceability of deployed models |
| 16 Attribution CLI | usability (U1), transparency |
| 17 Research robustness | (method) |

## How a step is reported

Each step's changelog entry and ADR contain:

1. the scenario(s) it targets;
2. the metric before (from the previous step, or this baseline) and after;
3. the `se-quality` report of its commit range;
4. the reproducibility check: `pytest -m slow` reproduces the committed
   results, or the results changed on purpose and were rerun.
