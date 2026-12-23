# 0024. One classification pipeline, and a thread limit per worker

- **Status:** Accepted (2026-12-22)
- **Source:** plan step 2; `authorship/runs/classification.py`, `authorship/models.py`, `authorship/config.py`, `authorship/cache.py`
- **Quality attributes:** modifiability (scenario M2), modularity, performance efficiency

## Context
The language × mode × length loop existed twice: `runs/experiment.py` ran it
for the Random Forest and `runs/baselines.py` for every other method. They
had drifted apart. Only the Random Forest could run on a subset of the
features, only its pipeline skipped a length without samples or checked the
books of cross_book, and its records did not name the method. A new method
also had to be listed in four places: `METHODS` and `BASELINES` in
`models.py`, and `Method` and `BASELINE_METHODS` in `config.py`. The neural
block (plan steps 3 and 4) would have paid that cost next.

Separately, every extraction worker started one thread per CPU, so four
workers on a 4-CPU machine ran 16 threads. The README asked the user to set
`OMP_NUM_THREADS` by hand (ADR 0022).

## Decision
- `runs/classification.py` holds the one loop, with the feature selection,
  the CSVs and the run records. `runs/experiment.py` keeps the extraction
  and calls it for the Random Forest; `runs/baselines.py` calls it for the
  chosen methods and draws the figures.
- `models.METHODS` is the only list of methods. `Method.group` says which
  command runs one, `BASELINES` and `FUSIONS` are derived from it, and the
  configs validate names against it.
- `authorship baselines` takes `--features`, `--exclude-features` and
  `--tag`, and writes to `results/feature_sets/<tag>/baselines/<method>/`,
  with a `feature_set.json` of its own so that it never overwrites the one
  of the Random Forest. A selection with a text-only method is an error,
  because it would change nothing.
- `cache.fill` gives each worker an equal share of the CPUs through the
  environment the worker starts with. It is in the cache, not in the
  StyloMetrix extractor, so every extractor gets it. A variable the user has
  set is kept, and the run record lists the limits.

## Alternatives considered
- One command for all methods: would break the configs, the `argv` of the
  committed records and the MLflow experiment of each script.
- `torch.set_num_threads` in the worker: covers torch only, not the BLAS
  library of numpy, and every extractor would have to repeat it.

## Consequences
- A method added to `METHODS` gets both modes, every length, ablations,
  records and MLflow without another change.
- Every record now names its `method` and its `model`. The Random Forest's
  records keep `settings.classifier` too, so its MLflow parameters stay
  comparable with older runs.
- `experiment` extracts the vectors of every language before it classifies.
  Classification no longer starts while another language is still missing.
- The CPU share is read from the process's CPU affinity. A container limited
  by a CPU quota (`docker run --cpus`) is not detected; set
  `OMP_NUM_THREADS` there.

## Measured effect
Footprint (`se-quality e71034d..`, working tree): the new
module and its tests +306 / −0 lines; outside it, 10 files with +235 / −283
lines. 0 layer violations.

- Places to edit for a new method: 4 → 1. Methods that support feature-set
  ablations: 1 → 6 of 8 (the other two read only the text).
- Copies of the pipeline: 2 → 1. The code did not get shorter: the two run
  modules went from 245 to 77 non-blank lines, and the shared one has 169.
- Extraction with 4 workers on 4 CPUs, Ukrainian 500-word chunks from 4
  books, no parse cache: 20 chunks 574.9 s → 30.4 s, 4 chunks 126.7 s →
  14.9 s. One run each, so the exact factor is uncertain; ADR 0022 saw about
  5× on 6 cores. The vectors are identical to the published cache.
- Reproduction: all 11 classification configs were rerun with the new code
  on linux/amd64, with the published cache, after deleting the committed
  CSVs. All 78 classification CSVs are byte-identical, and so are the 3
  method figures (with matplotlib's default style; the machine's own setting
  used another font). The statistics and the feature importance were not
  rerun: their code and their input did not change. The committed run records
  are the ones of step 1a, so they do not have the new keys yet.
