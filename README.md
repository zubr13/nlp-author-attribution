# nlp-author-attribution

[![CI](https://github.com/zubr13/nlp-author-attribution/actions/workflows/ci.yml/badge.svg)](https://github.com/zubr13/nlp-author-attribution/actions/workflows/ci.yml)

An authorship-attribution system for **Ukrainian** texts, built around a
**hybrid method**: stylometric features
([StyloMetrix](https://github.com/ZILiAT-NASK/StyloMetrix), spaCy-backed),
character n-grams and neural embeddings, combined by late fusion (the neural
block joins the fusion next). The
same pipeline runs on an **English** corpus for comparison with a
well-studied language.

It is the software part of a dissertation in software engineering, so the
system is also the object of study: every design decision is recorded with
its measured effect on reproducibility, modifiability and performance.

- **Experiments:** 19 text lengths (100–3,000 words), two evaluation modes
  (`within_book`, and `cross_book` on books unseen in training), five
  classifiers plus three late-fusion strategies, feature-group ablations and
  importance, text normalization, and statistical tests on saved predictions.
- **Engineering:** a layered package with an `Extractor` interface, a
  versioned feature cache, saved splits, a run record next to every output,
  validated YAML configs, hash-pinned dependencies, MLflow as an index, and
  CI.

## Results at a glance

Mean accuracy over the 19 lengths, 5 authors per language:

| Method | UK within_book | UK cross_book | EN cross_book (comparison) |
| ------ | -------------: | ------------: | -------------------------: |
| Hybrid, weighted (char SVM + StyloMetrix + Modern-LiBERTa) | 0.977 | **0.897** | |
| Char 2–4-grams + linear SVM | 0.977 | 0.877 | 0.839 |
| Logistic regression on Modern-LiBERTa embeddings | 0.967 | 0.872 | |
| Late fusion, weighted (char SVM + StyloMetrix) | **0.984** | 0.863 | **0.868** |
| Burrows' Delta | 0.856 | 0.757 | 0.689 |
| Logistic regression on StyloMetrix | 0.885 | 0.724 | 0.727 |
| Random Forest on StyloMetrix | 0.837 | 0.664 | 0.699 |

On unseen Ukrainian books, character n-grams and the neural embeddings are
level (−0.003 for neural, Wilcoxon p = 0.76), and they fail on different
texts: the neural model is right on 176 of the 326 chunks the n-grams get
wrong. StyloMetrix is far behind both and adds a consistent gain to the
n-grams only in English (+0.029, p = 0.0002). The hybrid of all three beats the
n-grams alone (+0.021, p = 0.012), but StyloMetrix is not the reason: without
it the accuracy is the same. The Ukrainian numbers were recomputed on 2026-12-23, after one text
turned out to be filed under the wrong author ([NOTES.md](NOTES.md) §27).
Details and tests: NOTES.md §16–§27, [ADR 0026](docs/adr/0026-three-block-hybrid.md)
for the hybrid, and [ADR 0025](docs/adr/0025-neural-extractor.md) for the
encoder. The encoder may have read these public-domain books; on magazine
columns it is as accurate on texts it cannot have read as on texts it has
read ([ADR 0027](docs/adr/0027-texts-the-encoder-has-not-seen.md)).

![Accuracy by text length, per method](results/baselines/accuracy_by_method.png)

## Documentation

| | |
|---|---|
| [docs/PLAN.md](docs/PLAN.md) | development plan and progress |
| [docs/quality-model.md](docs/quality-model.md) | quality attributes, scenarios, metrics and baseline |
| [docs/adr/](docs/adr/README.md) | architecture decision records |
| [docs/changelog.md](docs/changelog.md) | what each plan step changed, with its measured effect |
| [NOTES.md](NOTES.md) | developer log: results and findings, by date |

## Authors

| Language  | Authors (5)                                                                                     |
| --------- | ----------------------------------------------------------------------------------------------- |
| English   | Jane Austen, Mark Twain, Charles Dickens, Arthur Conan Doyle, H. G. Wells                       |
| Ukrainian | Ivan Franko, Lesia Ukrainka, Ivan Nechui-Levytsky, Mykhailo Kotsiubynsky, Volodymyr Vynnychenko |

All texts are public domain (Project Gutenberg, Ukrainian Wikisource).

## Install

Python 3.11 (3.11.5 or newer: soupsieve 4 requires it). `requirements.lock`
pins every package of the environment the results were computed in, with
hashes, including StyloMetrix and both spaCy models:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --no-deps --require-hashes -r requirements.lock
pip install --no-deps -e .     # the `authorship` command
```

`--no-deps` is needed: StyloMetrix 0.1.9.1 declares `spacy==3.7.2` and
`morfeusz2` (Polish), and `uk_core_news_trf` declares `protobuf<3.21`; none
of them is needed (both models run on `spacy-curated-transformers`), so
`pip check` lists these three as expected.

`requirements.txt` lists the direct dependencies. After changing it, rebuild
the lock from a working environment; remove from the freeze the packages that
only `requirements-dev.lock` has (pytest, ruff, mypy, pip-audit and their
dependencies):

```bash
uv pip freeze --python .venv/bin/python > /tmp/freeze.txt
uv pip compile /tmp/freeze.txt --no-deps --generate-hashes --python-version 3.11.5 \
    --no-header --no-annotate -o requirements.lock
```

See [NOTES.md](NOTES.md) for the numpy / spaCy version story on recent macOS.

### Feature cache

StyloMetrix extraction takes about five hours and the neural one over an
hour and a half, and their cache (`results/features/`) is not in git. The
cache behind the committed results is published as release assets; download,
verify and unpack it with:

```bash
authorship cache fetch
```

`results/feature_cache.json` names the release and the checksum of each
archive (ADR 0023). Without it, `authorship experiment` rebuilds the cache.

### Docker (the reference environment)

The committed results are computed in the Docker image built from
`Dockerfile`: the same lock on Linux, with the CPU build of the locked torch
version (ADR 0022). Use it on machines with no wheel for the locked torch
(Intel Macs), or to reproduce the results exactly; the project folder is
mounted, so caches and results are written to it:

```bash
docker build -t nlp-author-attribution .
docker run --rm -v "$PWD":/work nlp-author-attribution pytest -m slow
docker run --rm -v "$PWD":/work nlp-author-attribution \
    authorship experiment --config configs/experiment/main.yaml --workers 4 --device cpu
```

Give Docker about 10 GB of memory for 4 extraction workers (each holds a
transformer model, about 0.9 GB). Each worker is limited to its share of the
CPUs (ADR 0024); set `OMP_NUM_THREADS` to choose the threads per worker
yourself. A full extraction of both corpora, raw
and normalized, takes about 5 hours on an 8th-generation Core i7.

## Code layout

One command, `authorship <command>`, runs every step (`authorship --help`
lists them). Each command is a module of `authorship/cli/`. The scripts in
the project folder (`python experiment.py …`, `download_corpus.py`,
`baselines.py`, `feature_importance.py`, `stats.py`, `textnorm.py`,
`plot.py`, `track.py`) are three-line shims that call the same `main`, so
older commands, configs and run records keep working; records name a run
by its script either way. The package has one module per layer of the
architecture:

| Module | Contents |
| ------ | -------- |
| `paths`, `seed`, `logs` | folder locations, the random seed, the log format |
| `corpus/` | the curated book list (`books.py`), the downloader, `corpus_manifest.json`; magazine columns (`columns.py`) and the look-up in the encoder's training corpus (`kobza.py`) |
| `preprocessing/` | text normalization (`textnorm.py`), chunks of L words (`chunks.py`) |
| `extractors/` | the `Extractor` interface (`base.py`); StyloMetrix (`stylometrix.py`) with parse-once (`book_parse.py`); neural embeddings (`neural.py`); the list of extractors (`registry.py`) |
| `cache` | the vector store, and filling it from any extractor with worker processes |
| `selection` | feature groups or codes chosen after the cache |
| `splits` | the saved within_book and cross_book assignments |
| `fusion` | late fusion: one model per input block, probabilities combined by a swappable strategy |
| `models` | every classifier in one registry: Random Forest, the four baselines, the three fusion methods |
| `evaluation` | scores and predictions on a saved split |
| `interpretation` | feature-group importance |
| `stats` | bootstrap intervals and tests on saved predictions |
| `plotting` | all figures |
| `config`, `run_record`, `tracking` | validated configs; what produced each output; the MLflow index of those records |
| `runs/` | one module per command, from the arguments to the files in `results/` |
| `cli/` | the `authorship` command: one module per command, parsing its options |

Each module imports only from the rows above it, and none imports a script;
`tests/test_architecture.py` checks both. A new extractor implements
`Extractor` (a spec with id, version and schema; jobs for the missing chunks;
a worker initializer) and is one entry in `extractors/registry.py`: it gets
the cache, the worker processes, resuming, `--extractor` and every
classifier that reads features. A new classifier is one entry in
`models.METHODS`: the commands, configs, feature-set ablations, run records
and MLflow pick it up from there. `runs/classification.py` is the one
pipeline behind `authorship experiment` and `authorship baselines`.

## Development

```bash
pip install --no-deps --require-hashes -r requirements-dev.lock   # pytest, ruff, mypy, pip-audit
pytest                      # fast tests on a tiny synthetic corpus (a few seconds)
pytest -m slow              # needs the spaCy models; uses results/features/ if built
ruff check .                # lint, including bandit security rules
mypy                        # type check (settings in pyproject.toml)
pip-audit -r requirements.lock --no-deps --disable-pip            # known vulnerabilities
pip-audit -r requirements-dev.lock --no-deps --disable-pip
```

### Software-quality report

`tools/se_quality.py` measures a change for the quality model in
[docs/quality-model.md](docs/quality-model.md): where its lines went (the new
module against everything outside it) and the architecture at both ends of
the range (modules, import edges, layer violations, entry scripts, tests,
hard-coded `"en"`/`"uk"` literals). It reads git directly and needs only the
standard library:

```bash
python tools/se_quality.py 6487475..HEAD                           # a range of commits
python tools/se_quality.py HEAD.. --module authorship/fusion.py    # uncommitted work, with its new module
python tools/se_quality.py HEAD.. --tests                          # plus tests collected and coverage (needs the env)
```

The layer table lives in `tools/layers.py`, shared with
`tests/test_architecture.py`; a new layer is added there.

`requirements-dev.lock` is compiled from `requirements-dev.txt` with
`-c requirements.lock`, so the dev tools never change a runtime package:

```bash
uv pip compile requirements-dev.txt -c requirements.lock --python-version 3.11.5 \
    --generate-hashes --no-header -o requirements-dev.lock
```

The fast tests (`tests/`) build a corpus of three synthetic authors in a
temporary folder and never touch `results/`. They check text normalization,
chunk windows, parse segments and cutting chunks out of them, extractor
version ids (equal to the cache folders in `results/features/`), the vector
cache and filling it through the `Extractor` interface, feature selection,
saved splits, evaluation of every registered model, Burrows' Delta, the
statistics, the configs (each file in `configs/` must give the same
arguments as the command line recorded for its committed run), what a run
record becomes in MLflow, and the import layers of the package (only
`tracking` imports MLflow), plus a fixed-seed check: chunks, splits, per-fold accuracy and
predictions of the tiny corpus must stay exactly the same. The slow tests
check that a chunk cut from a book parse gets the same StyloMetrix vector as
the chunk parsed alone, that the cached vectors reproduce the committed
`results/all_results*.csv` at lengths 100, 1000 and 3000, and that records
are logged to a temporary MLflow database once each, with telemetry off.

Accepted vulnerabilities are listed, each with its reason, in
`.github/pip-audit-accepted.txt`: scikit-learn 1.4.2 (fixed in 1.5.0, which
may change the results), setuptools 81 (torch 2.11 needs < 82), torch 2.11
(low) and pillow 13.0.0 (a crash in `ImageMath`, which this project does not
use; no fixed release yet). Pass them to `pip-audit` with `--ignore-vuln`, as CI does.
The setuptools entries go once torch is upgraded (plan step 9).

### Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and every pull
request:

- **checks:** installs the locked environment (torch from the PyTorch CPU
  index, the same version), then `ruff`, `mypy`, the fast tests with
  coverage, the slow tests, and the `tools/se_quality.py` report of the
  pushed commits in the job summary.
- **audit:** `pip-audit` on both locks, ignoring only the accepted list. It is
  a separate job, so a new advisory in a dependency shows up even when the
  code checks pass.

The slow tests that compare the cached feature vectors with the committed
results run in CI too: it fetches the published cache first (ADR 0023).

## Run

Every command below also runs as the older script: `authorship experiment …`
is `python experiment.py …`, `authorship download` is
`python download_corpus.py`, `authorship importance` is
`python feature_importance.py`.

```bash
# once: corpora (idempotent, skips present files; rewrites corpus_manifest.json)
authorship download
# rebuild corpus_manifest.json from local files only (offline)
authorship download --manifest-only
# re-fetch every source and record whether it still matches the local copy
authorship download --manifest-only --verify-sources

# the main results (both modes, shares the same feature cache), from its config:
authorship experiment --config configs/experiment/main.yaml
# the same with options only (default mode: within_book):
authorship experiment --mode both

# plot within-book only
authorship plot
# four-line overlay (EN/UK within vs. cross) after a cross-book run:
authorship plot --compare results/all_results_cross_book.csv
```

### Configs

Each committed result has a YAML config in `configs/`, one file per
experiment:

| Config | Results |
| ------ | ------- |
| `experiment/main.yaml` | `results/` |
| `experiment/normalized.yaml` | `results/normalized/` |
| `experiment/uk_no_pos.yaml`, `experiment/uk_only_<group>.yaml` | `results/feature_sets/<tag>/` |
| `baselines/raw.yaml`, `baselines/normalized.yaml` | `results/baselines/`, `results/normalized/baselines/` |
| `baselines/fusion.yaml` | `results/baselines/fusion_{mean,weighted,stacking}/` |
| `baselines/hybrid.yaml` | `results/baselines/hybrid_*/` |
| `baselines/readable.yaml` | `results/baselines/readable*/` |
| `baselines/masked.yaml` | `results/baselines/char_svm_masked/` |
| `feature_importance/cross_book.yaml` | `results/importance/cross_book/` |
| `feature_importance/hybrid.yaml` | `results/importance/cross_book/hybrid_weighted/` |
| `unseen/columns.yaml` | `results/unseen/` |
| `topics/columns.yaml`, `topics/neural_likeness.yaml` | `results/topics/words/`, `results/topics/neural/` |

```yaml
# configs/experiment/uk_no_pos.yaml
script: experiment.py
only: uk
mode: cross_book
exclude_features: [PartOfSpeech]
tag: uk_no_pos
```

`experiment.py`, `baselines.py` and `feature_importance.py` take
`--config FILE`. A key is the option of the same name (`exclude_features` for
`--exclude-features`), and `script` names the script the file is for. Missing
keys take the defaults below. Options given on the command line override the
file, for example `--config configs/experiment/main.yaml --lengths 100 200`
or `--no-normalize`.

`authorship/config.py` validates files and command line alike with Pydantic: unknown
keys, a config for another script, repeated or out-of-range lengths, unknown
modes, a feature selection without `tag`, and tags or feature names that are
not plain names all stop the run before anything is computed. Files are read
with `yaml.safe_load` (no Python objects) and limited to 64 KB. Every run
record gets a `config` section: the file (path and SHA-256), if any, and the
values the run used.

Not in the configs: the random seed, the 40 chunks per author, the 5 folds,
the overlap threshold and the classifier settings. Saved splits and cached
vectors depend on them, so they stay in code (`seed.py`,
`preprocessing/chunks.py`, `splits.py`, `models.py`); every run record lists
them under `settings`.

### CLI

- `--mode within_book` (default) — StratifiedKFold on all chunks; book metadata
  kept for alignment but not used in splitting, so chunks of the same book can
  be in both train and test.
- `--mode cross_book` — For each `r` in `0..min_books-1` (min over authors of
  `*.txt` count), the `r`‑th book of each author is **held out for testing**;
  train = all other books and chunks. Test chunks whose text also occurs in a
  training book of the same author are excluded (see below). Output:
  `all_results_cross_book.csv`, `round` = `r` (and `fold` empty in CSV), std
  is across rounds, not 5.
- `--mode both` — runs `within_book` and `cross_book` sequentially.
- `--features NAME…` / `--exclude-features NAME…` — classify with a subset of
  the cached features. `NAME` is a StyloMetrix group or a feature code;
  `--list-features` prints both for each language. Groups differ by language
  (`Lexical`, `PartOfSpeech`, `Syntactic` exist in both; `Grammar`,
  `READABILITY` only in UK; `VerbTenses`, `Pronouns`, `Statistics`, `General`,
  `Hurtlex` only in EN), so a name missing in one language is ignored there,
  and a selection that leaves a language with no features is an error. No
  re-extraction is needed.
- `--normalize` / `--no-normalize` — features from normalized chunk texts (see
  [Text normalization](#text-normalization)); results in `results/normalized/`.
- `--workers N` (default 2) — processes that extract missing StyloMetrix
  vectors in parallel before classification; each loads its own spaCy model
  (up to ~3 GB of memory on the CPU).
- `--device auto|cpu|gpu` (default `auto`) — where spaCy runs. `auto` uses the
  GPU (CUDA or Apple MPS) when available and the CPU otherwise; `gpu` fails
  without one. The vectors are identical on both, so the cache is shared. MPS
  is not visible inside a sandboxed shell (e.g. a Cursor agent sandbox), where
  `auto` falls back to the CPU.
- `--parse book|chunk` (default `book`) — how StyloMetrix gets its spaCy
  parse; see [Parsing](#parsing). `baselines.py` and `feature_importance.py`
  take the same option, to read the matching cache.
- `--tag NAME` — required with a feature selection. Results are written to
  `results/feature_sets/<NAME>/` (same CSV names as below) together with
  `feature_set.json` (the selection and the resolved feature codes per
  language), so the full-feature results in `results/` are never overwritten.
  Plot with `authorship plot --input results/feature_sets/<NAME>/all_results.csv`.

```bash
authorship experiment --only uk --mode both --exclude-features PartOfSpeech --tag uk_no_pos
authorship experiment --only uk --mode both --features Lexical --tag uk_lexical
```

Saved splits: `results/splits/<lang>/<mode>_<L>.json` (committed) record the
train/test assignment of every chunk by text hash, with `corpus_version` and
the split parameters. A run reuses a saved split while all three still match
and rebuilds it otherwise, so every model evaluated on the same corpus sees
exactly the same folds and rounds.

- `within_book`: `n_folds` and each chunk's `fold`.
- `cross_book`: `rounds` (held-out book per author) and, for each chunk,
  `test_round`, `overlap` and `excluded`. `overlap` is the share of the
  chunk's word 8-grams (lowercased, ї/ґ folded) that also occur in the
  author's other books, ignoring 8-grams found in books of more than one author
  (tables of contents, stock phrases). Chunks with `overlap >= 0.10` are left
  out of the test set; they still train in the other rounds.

Feature cache: `results/features/<lang>/stylometrix-<version_id>/`, one store
per language and extractor version, shared by all lengths and modes:

- `vectors.parquet` — one row per chunk, indexed by the SHA-256 of its text;
  only chunks not yet in the store are sent to StyloMetrix. A run first
  collects the chunks of every length, extracts the missing ones (`--workers`,
  `--device`) and saves the store about once a minute, so an interrupted run
  resumes where it stopped. The other scripts only read the store and stop
  if a chunk is missing.
- `extractor.json` — what `version_id` hashes: StyloMetrix and spaCy versions,
  spaCy model name and version, the metric list (custom metrics included)
  and, for `--parse book`, the segmentation and normalization settings.
  Changing any of them starts a new store instead of reusing stale vectors.
- `schema.json` — code, StyloMetrix category and English name of each feature.

### Parsing

The spaCy transformer parse is about 90% of the extraction time. Every
chunk is a window of a book, and the windows of the 19 lengths overlap, so
parsing every chunk on its own (`--parse chunk`) parses the same text again
and again: 3.4M words for English and 2.7M for Ukrainian, against corpora of
2.6M and 0.7M words.

`--parse book` (the default) parses each book once:

1. The book is cut into segments of about 500 words. Each segment ends at the
   first sentence end (`.`, `!`, `?`, `…`, possibly followed by closing
   quotes or brackets) within 100 words after the 500th word. The cuts are
   made on the raw tokens, so raw and normalized books have the same segments.
2. Only the segments that some chunk touches are parsed: 2.0M words for
   English and 0.67M for Ukrainian. Every parse is saved in
   `results/parses/<lang>/<spacy model>-<id>/` (spaCy `DocBin`, keyed by the
   segment text, about 13 KB per segment), so later runs, new lengths or new
   metrics need no parsing at all.
3. Each chunk is cut out of the concatenated segment parses and becomes its
   own `Doc` (`Span.as_doc`; tokens whose head lies outside the chunk are
   attached to its root). Only the StyloMetrix pipe runs on it.

A chunk's vector therefore depends on the text around it, so raw and
normalized runs get separate stores. Vectors from the two parse modes are
not identical, because a transformer tags a token slightly differently when
the text starts somewhere else; see section 20 of [NOTES.md](NOTES.md) for
how much this changes and the check that the results agree.

## Corpus manifest

`corpus_manifest.json` (committed) has one record per text: path, language,
author, work, genre, edition, source URL, word count, sha256, download time,
optional `notes` on known problems, and `provenance`:

- Wikisource: the pages the text was assembled from, with revision ids.
- Gutenberg: release date and "most recently updated" date from the header.
- `status`: `downloaded` (recorded at download), `matches_source` (a later
  re-fetch gave identical text) or `source_changed` (the live source now
  differs; the local file is kept). For changed Wikisource works each page
  also has `revid_at_download`, the revision current at download time.

`corpus_version` is a hash of all paths and text hashes, so it changes exactly
when a text changes. Work, genre and notes are curated in
`authorship/corpus/books.py`.

## Length grid (words)

Step 50: 100–500 (100, 150, …, 500); step 100: 500–1000; step 250: 1000–1500
(1000, 1250, 1500); step 500: 1500–3000 (1500, 2000, 2500, 3000) — 19
lengths, deduplicated on boundaries (see `DEFAULT_LENGTHS` in
`authorship/config.py`).

## Output

| File                                                                               | Content                                                                                                                                                                  |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `english.csv`, `ukrainian.csv`                                                     | `mode, language, length, fold, round, accuracy, macro_f1, n_test, n_excluded` (within: `round` null; cross: `fold` null; `n_excluded` = test chunks dropped for overlap) |
| `predictions.csv`, `predictions_cross_book.csv`                                    | predicted author of every test chunk: `mode, language, length, fold, round, text_sha256, book, author, predicted` (input of `stats.py`)                                  |
| `all_results.csv`                                                                  | from `--mode within_book`                                                                                                                                                |
| `all_results_cross_book.csv`, `english_cross_book.csv`, `ukrainian_cross_book.csv` | from `cross_book` or `both`                                                                                                                                              |
| `accuracy_vs_length.png`                                                           | from `plot.py`                                                                                                                                                           |
| `run_within_book.json`, `run_cross_book.json`                                      | run record for the CSVs of that mode (see below)                                                                                                                         |

### Run records

Every run writes a JSON record next to its CSVs: `run_<mode>.json` from
`experiment.py` and `baselines.py`, and `run_<lang>.json` from
`feature_importance.py`. It holds:

- `git`: the commit, plus `dirty`, the changed tracked files with a hash of
  `git diff HEAD`, and hashes of untracked `.py` files. Commit before a run
  you want to cite, so the record points at exactly the code that ran.
- `corpus`: `corpus_version` and whether `corpus_manifest.json` matches it.
- `extractors`: the extractor `version_id`, cache directory, StyloMetrix,
  spaCy and model versions, and the metric list.
- `settings` and `split_params`: lengths, seed, samples per author, all
  classifier parameters, and the split parameters.
- `packages`, `python`, `platform`: every installed package and its version.
- `data_quality`: per language and length, `n_samples` and `n_nan_dropped`,
  which features were NaN, and how many dropped rows each author lost.
  StyloMetrix returns NaN when a metric fails, and those rows are left out of
  training and testing.
- `argv`, `started_at`, `finished_at`, `outputs`.

Paths are relative to the project; the record has no user or host names.

### MLflow

Every script (`experiment.py`, `baselines.py`, `feature_importance.py`,
`stats.py`, `textnorm.py`) also logs each run record to MLflow, with a local
SQLite database in `results/mlflow/` (not in git). `--no-mlflow` turns this
off. The files in `results/` stay the source of truth; MLflow is an index
over them for searching, comparing and charting runs:

```bash
authorship track sync      # log every record in results/ not logged yet (after a clone, or after --no-mlflow)
authorship track ui        # browse at http://127.0.0.1:5000 (--port to change)
```

Each record becomes one run:

- experiment: `classification` (Random Forest, baselines, feature sets and
  normalized runs together, so their curves share one chart),
  `feature_importance`, `stats` or `textnorm`; the run name is the record's
  path in `results/` (e.g. `feature_sets/uk_no_pos/cross_book`);
- parameters: `method`, `mode`, `feature_set`, `normalize`, the corpus
  version, extractor versions, and every classifier, split and config setting;
- metrics: `<lang>/accuracy`, `<lang>/accuracy_std` and `<lang>/macro_f1`
  with the text length as the step, so the MLflow chart is the
  accuracy-by-length curve, plus `<lang>/mean_accuracy`; importance per group
  and length; and the numbers of `stats.py` (Friedman p, mean ranks, plateau
  lengths, McNemar p and differences by length);
- tags: git commit and dirty state, `argv`, record path and SHA-256;
- artifacts: the record and its output files.

A record is logged once (by its SHA-256), so `sync` can run any time; a
rerun that rewrites a record adds a new run and keeps the old one. If
logging fails, the results are still written and the script only warns. To
rebuild the index, delete `results/mlflow/` and run `authorship track sync`.
MLflow's telemetry is turned off before it is imported, and the UI listens
on 127.0.0.1 only.

## Statistical evaluation

`stats.py` works on the saved predictions only (no retraining, seconds) and
writes to `results/stats/`:

```bash
authorship stats summary          # intervals per length, plateau, EN vs. UK
authorship stats compare results/predictions_cross_book.csv \
    results/feature_sets/uk_no_pos/predictions_cross_book.csv
authorship stats friedman results/predictions_cross_book.csv \
    results/feature_sets/uk_only_{Lexical,Grammar,PartOfSpeech,Syntactic,READABILITY}/predictions_cross_book.csv \
    --labels all Lexical Grammar PartOfSpeech Syntactic READABILITY --only uk --name uk_groups
```

- `summary`: `summary.csv` with accuracy and macro-F1 per mode, language and
  length (pooled over folds or rounds) and 95% bootstrap intervals, plus
  `gap_to_longest` (accuracy at 3000 words minus this length, with an
  interval). The log names the shortest length from which no length is
  significantly below the longest one. `languages.csv` /
  `languages_overall.csv`: English minus Ukrainian per length (bootstrap
  interval, Holm-corrected p) and a Wilcoxon signed-rank test over the 19
  lengths. `accuracy_ci.png`: both metrics with interval bands.
- `compare A B`: two settings on the same test chunks. Per length: B − A
  with a paired bootstrap interval, the chunks only A or only B got right,
  and an exact McNemar test (Holm-corrected over lengths). `_overall.csv`: a
  Wilcoxon signed-rank test over lengths. Stops if the files' test chunks
  differ (other corpus version or splits).
- `friedman A B C …`: Friedman and Iman–Davenport tests over
  (language, length, fold/round) blocks, Nemenyi post-hoc p-values and
  critical difference, and a critical-difference diagram (`_cd.png`).
  `--metric macro_f1`, `--mode within_book`, `--only uk|en` select the blocks.

Bootstrap: books are resampled within each author (`--unit book`, default),
because chunks of one book are not independent; `--unit chunk` resamples
chunks and gives narrower intervals. Macro-F1 averages the F1 of the authors
present in the test set, each with equal weight, so an author the model
fails on is visible even when they have few test chunks. Each command
writes a `run_<output>.json` record with the input files' hashes.

## Feature importance

```bash
authorship importance                      # both languages, all lengths, cross_book
authorship importance --only uk --lengths 500 1000 --mode within_book
```

Reads only the feature cache and saved splits (run `experiment.py` for the
same lengths first) and uses the same classifier. For every length and every
fold or round it measures, on the test chunks:

- `permutation_drop` — accuracy lost when all features of one StyloMetrix group
  are shuffled together across test chunks (mean of 10 shuffles). Shuffling a
  whole group sidesteps correlated features hiding each other.
- `only_accuracy` / `without_accuracy` — a model retrained on that group alone,
  or on everything except it.
- add-features curve — features ranked by the full model's impurity importance
  (from training chunks only), accuracy with the top-k for growing k.

Output in `results/importance/<mode>/`: `group_importance_<lang>.csv`,
`feature_importance_<lang>.csv` (importance and rank of every feature per
round), `add_features_curve_<lang>.csv`, and the plots
`group_importance_<lang>.png` and `add_features_<lang>.png`, plus the run
record `run_<lang>.json`. Each run overwrites the files of the languages it
covers.

## Baselines

```bash
authorship baselines                                   # the four baselines, both modes, both languages
authorship baselines --methods char_svm delta --mode cross_book --only uk
authorship baselines --config configs/baselines/fusion.yaml   # the three fusion methods (about an hour)
authorship stats friedman results/predictions_cross_book.csv \
    results/baselines/{logreg,hgb,char_svm,delta}/predictions_cross_book.csv \
    --labels rf logreg hgb char_svm delta --name methods_cross_book
```

Every method runs on the same chunks and saved splits as `experiment.py`
(the StyloMetrix cache must exist for those lengths), so `stats.py compare`
and `friedman` apply directly. Fixed, common settings; nothing is tuned.

| Method     | Input       | Model                                                                                    |
| ---------- | ----------- | ---------------------------------------------------------------------------------------- |
| `logreg`   | StyloMetrix | standardized features, logistic regression (`C=1`)                                       |
| `hgb`      | StyloMetrix | `HistGradientBoostingClassifier` (defaults)                                              |
| `char_svm` | chunk text  | TF-IDF of character 2–4-grams (case kept, sublinear tf, `min_df=2`), `LinearSVC` (`C=1`) |
| `delta`    | chunk text  | Burrows' Delta on the 300 most frequent words of the training chunks                     |

Output in `results/baselines/<method>/`: `all_results[_cross_book].csv` and
`predictions[_cross_book].csv` (same format as `experiment.py`) and
`run_<mode>.json`. `results/baselines/accuracy_by_method.png` plots the mean
accuracy per length of every method next to the Random Forest.

The methods that read StyloMetrix features take the feature selection of
`experiment.py`, for example the Grammar group alone with logistic
regression (output in `results/feature_sets/<tag>/baselines/<method>/`):

```bash
authorship baselines --only uk --mode cross_book --methods logreg --features Grammar --tag uk_only_Grammar
```

### Neural embeddings

`--extractor neural` replaces the StyloMetrix features with the mean-pooled
embeddings of [Modern-LiBERTa](https://huggingface.co/Goader/modern-liberta-large)
(Ukrainian only, frozen, ADR 0025). The first command also fills their cache
(1.64 GB model download, then about 1.5 hours on a 4-CPU cloud machine):

```bash
authorship experiment --config configs/experiment/neural.yaml   # Random Forest, results/neural/
authorship baselines --config configs/baselines/neural.yaml     # logistic regression, results/neural/baselines/
```

### Fusion

Does StyloMetrix add anything beyond character n-grams? The fusion methods
(`authorship/fusion.py`) fit two block models on the same training chunks,
`char_svm` on the text (with Platt-scaled probabilities, `models.PlattSVM`:
`CalibratedClassifierCV`, sigmoid, 3 folds or fewer if an author has fewer
chunks, the final SVM fit on all training chunks) and `logreg` on the
StyloMetrix features, and combine their class probabilities:

| Method            | Strategy                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------------- |
| `fusion_mean`     | average of the two blocks' probabilities                                                     |
| `fusion_weighted` | weighted average; weights on a 0.1 grid, chosen by the log loss of out-of-fold probabilities |
| `fusion_stacking` | logistic regression on the out-of-fold probabilities of both blocks                          |

Out-of-fold probabilities come from 3 inner folds of the training chunks
only, built like the outer split: in cross_book each inner fold holds out
whole books of every author (chunk folds if an author has one training book,
with a warning), in within_book the folds are stratified by author. The
strategy is a class in `fusion.STRATEGIES` and a block is a `(name, input,
model)` entry in `models.FUSION_BLOCKS` or `models.HYBRID_BLOCKS`, so a new
block or strategy needs no change elsewhere.
`results/baselines/accuracy_fusion.png` plots each block alone next to the
fusions; test them with `stats.py compare`:

```bash
authorship stats compare results/baselines/char_svm/predictions_cross_book.csv \
    results/baselines/fusion_weighted/predictions_cross_book.csv
```

### Hybrid

The hybrid methods add a third block to these two: logistic regression on the
Modern-LiBERTa embeddings (Ukrainian only, ADR 0026). They read the
StyloMetrix and the neural cache.

| Method                | Blocks                                       | Strategy |
| --------------------- | -------------------------------------------- | -------- |
| `hybrid_weighted`     | char SVM, StyloMetrix, Modern-LiBERTa        | weighted |
| `hybrid_mean`         | char SVM, StyloMetrix, Modern-LiBERTa        | mean     |
| `hybrid_stacking`     | char SVM, StyloMetrix, Modern-LiBERTa        | stacking |
| `hybrid_char_neural`  | char SVM, Modern-LiBERTa                     | weighted |
| `hybrid_style_neural` | StyloMetrix, Modern-LiBERTa                  | weighted |

```bash
authorship baselines --config configs/baselines/hybrid.yaml            # about 1 hour on 4 CPUs
authorship importance --config configs/feature_importance/hybrid.yaml  # what the hybrid decides on, about 4 min
authorship stats groups results/baselines/{char_svm,logreg}/predictions_cross_book.csv \
    results/neural/baselines/logreg/predictions_cross_book.csv \
    results/baselines/hybrid_weighted/predictions_cross_book.csv \
    --labels char_svm stylometrix neural hybrid_weighted --name hybrid_weighted
```

`stats groups` pools the test chunks over four groups of lengths and tells
whether the hybrid meets the dissertation's criterion: macro-F1 not below its
best single block in any group, and higher in at least one.

**Result** (unseen Ukrainian books, mean over 19 lengths): `hybrid_weighted`
reaches 0.897, the char SVM 0.877 (+0.021, Wilcoxon p = 0.012); macro-F1 0.854
against 0.821. The gain comes from short texts and from the neural block:
without StyloMetrix the accuracy is the same. The criterion is not met yet, because the
hybrid is slightly below the best block at 500–900 and 1500–3000 words.
`results/baselines/accuracy_hybrid.png` plots the variants.

## Explained decisions

The hybrid averages probabilities, and most of its decisions rest on the
neural block, which nobody can read. The `readable` methods use the same three
blocks as a sum of scores ([ADR 0028](docs/adr/0028-readable-base-neural-correction.md)):
n-grams and StyloMetrix decide, the neural model corrects them. Every n-gram
and every feature then has an exact share in the lead of the chosen author
over the second one.

| Method            | The neural model corrects |
| ----------------- | ------------------------- |
| `readable`        | nothing |
| `readable_gated`  | only the decisions the base is unsure about |
| `readable_neural` | every decision |

```bash
authorship baselines --config configs/baselines/readable.yaml  # about 15 min on one CPU
authorship explain run                                         # what the decisions of readable_gated rest on
authorship explain removal                                     # are the explanations true? Needs both language models
```

[results/explain/examples.md](results/explain/examples.md) shows seven
decisions as a reader would see them: n-grams with the place where they stand,
how often each author uses them, a passage from a known text, StyloMetrix
features, and the share of the neural model.

**Result** (unseen Ukrainian books, mean over 19 lengths): `readable_gated`
reaches 0.883, and 70% of its decisions rest on readable features alone. That
is 0.016 below `hybrid_weighted`, more than the 0.01 accepted before the test,
and not significantly above the char SVM (0.877). With the neural model in
every decision (`readable_neural`) it is 0.888. StyloMetrix does not help the
base: n-grams alone are better on new books (0.877 against 0.858).
Deleting the 10% of the words that an explanation names changes the answer in
31% of the texts, deleting random words of the same lengths in 14%.

## Texts the encoder has not seen

```bash
authorship unseen collect --config configs/unseen/columns.yaml   # look up and download the texts, about 2 hours
authorship unseen run --config configs/unseen/columns.yaml       # vectors and results
authorship unseen books --config configs/unseen/columns.yaml     # which of our books the encoder's corpus lists
```

Modern-LiBERTa may have read the books it is tested on. This check compares
the methods on two sets of magazine columns by the same authors
([ADR 0027](docs/adr/0027-texts-the-encoder-has-not-seen.md)): *unseen*
columns, published after the weights were uploaded (2025-05-30), and *read*
columns, whose pages are listed in Kobza, the model's public training corpus.
Each method is trained and tested within one set, on five folds of whole
texts. If prior reading helped the encoder, its margin over the methods
without pre-training would be smaller on the unseen texts.

The authors, dates and lengths are in the config; the list of authors is
provisional. The texts are copyrighted, so they stay in the git-ignored
`columns_dataset/`, and `columns_manifest.json` keeps their links, dates and
checksums. `results/unseen/<set>/` has the scores per fold, the predictions,
`summary.csv` (accuracy and macro-F1 per method and set of texts) and
`margins.csv` (each margin on both sets, and its change).

**Result** (558 columns by five authors, 100–400 words): the neural model is
as accurate on unseen columns (0.966) as on read ones (0.963). Its margin over
the char SVM is +0.023 on read and +0.009 on unseen texts; the change is not
significant (95% interval −0.035 to 0.008), and with the four authors of one
magazine there is none (+0.012 on both). So a large advantage from prior
reading is ruled out for columns. A small one is not, and novels, which are
online in many copies, may differ: 9 of our 22 Ukrainian books are listed in
Kobza (`results/unseen/books_in_corpus.csv`).

## When the topic changes

```bash
authorship topics count --config configs/topics/columns.yaml          # which topics the authors share
authorship topics run --config configs/topics/columns.yaml            # about 35 min on 4 CPUs
authorship topics run --config configs/topics/neural_likeness.yaml    # the check, about 5 min
authorship baselines --config configs/baselines/masked.yaml           # n-grams without word stems, on the books
```

Does a method know the author, or the topic? Each magazine column is tested with
training texts that are close to it in topic or far from it
([ADR 0029](docs/adr/0029-topic-change-without-topic-labels.md)). In the hardest
condition (`misleading`) the author's own training texts are far from it and
everybody else's are close. `char_svm_masked` is the char SVM on texts whose content words
have lost their stems: "у великій хаті" becomes "у *ій *ті".

**Result** (558 columns by five authors, 200 and 400 words):

| Method | Mixed topics (`random`) | `misleading` |
| ------ | ----------------------: | -----------: |
| Char SVM | 0.925 | 0.577 |
| Modern-LiBERTa | 0.967 | 0.777 |
| Hybrid, weighted | 0.968 | 0.778 |
| StyloMetrix | 0.842 | 0.717 |
| Char SVM without word stems | 0.923 | 0.801 |
| The last one and Modern-LiBERTa, equal weights | 0.974 | 0.838 |

Every method depends on topic. N-grams without word stems lose nothing on mixed
topics and much less than plain ones when the topic misleads. Which loses more, the
neural model or plain n-grams, depends on how likeness of topic is measured. StyloMetrix
does not raise the accuracy of the hybrid here either. The last row was added
after the first run. On unseen books, n-grams without stems are as accurate as
plain ones (0.878 and 0.877 over 19 lengths).

## Text normalization

```bash
authorship textnorm                          # how often each rule fires, per author
authorship experiment --normalize --mode both   # extracts StyloMetrix for the normalized texts
authorship baselines --normalize
authorship stats compare results/predictions_cross_book.csv \
    results/normalized/predictions_cross_book.csv --labels rf_raw_cross rf_norm_cross
```

`authorship/preprocessing/textnorm.py` removes source typography and text that is not the author's:

- Whole lines or blocks: Wikisource footnotes (`↑ …`), separator lines
  (`——————`, `* * *`), Gutenberg `[Illustration…]` / `[Copyright…]` blocks,
  and footnote bodies (`[1] …`, `[*] …`, `[*Footnote…]`). Author footnotes are
  removed too, as apparatus outside the main text. Ukrainka's `[…]` stage
  directions and Twain's bracketed asides are kept.
- Inside tokens: `_italics_` and `*` markers, footnote references (`[1]`,
  `{1}`), stress marks after Cyrillic letters, Unicode NFC, and one form each
  for the apostrophe (`'`), double quotes (`"`), dash (`—`) and ellipsis
  (`...`).

Spelling is not normalized (Franko's Galician orthography stays).
`results/normalization/changes.csv` lists how often each rule fired per author.

Normalized runs keep the raw chunk windows: the windows are counted on the
raw tokens and only their text is normalized. So they cover the same
passages, they use the saved splits as they are, and `text_sha256` in the
predictions is still the hash of the raw chunk, so `stats.py compare` pairs
raw and normalized runs chunk by chunk. A window loses the tokens of removed
blocks (a few Franko windows that were mostly footnotes keep under 90%). The
feature cache is keyed by the normalized text, so raw and normalized vectors
sit side by side. Results: `results/normalized/` (Random Forest) and
`results/normalized/baselines/<method>/`; the run records hold the rule set
under `settings.normalization`.

## Experiment design (short)

- Each `*.txt` = one _book_; chunks are **non-overlapping** and never span files.
- Per author, up to `ceil(40 / n_books)` random windows from each file, then
  trim to 40/author if needed, so _every_ book is represented when long enough
  (needed for cross-book).
- 5 classes; chance accuracy = 0.20.

For cross-book, expect **lower** accuracy than within-book: test passages come
from books the model has never seen.
