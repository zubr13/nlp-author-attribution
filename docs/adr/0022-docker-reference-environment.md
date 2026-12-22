# 0022. The committed results are computed in the Docker environment (linux/amd64)

- **Status:** Accepted (2026-12-22)
- **Source:** reproduction of the results on a new machine; `Dockerfile`, `tools/compare_runs.py`, NOTES.md §26
- **Quality attributes:** reproducibility, validity of the evaluation; also performance (extraction cost)

## Context
The results up to commit `51d1e3d` were computed on an Apple Silicon Mac
(macOS, arm64), which is no longer available. The machine now used is an Intel
Mac, for which the locked torch 2.11 has no wheel. The feature cache
(`results/features/`, `results/parses/`) is not in git, so every
StyloMetrix result had to be recomputed before plan step 2, whose check is
that the committed results are reproduced.

A Docker image (`Dockerfile`) installs the same lock on Linux, with the CPU
build of the same torch version, as CI does (ADR 0019). Recomputing the cache
there (about 5 hours) and rerunning every result gave:
- identical splits and test chunks everywhere;
- byte-identical predictions for every method except the Random Forest:
  logistic regression and gradient boosting on StyloMetrix, the char SVM,
  Burrows' Delta and the three fusion methods;
- Random Forest predictions that differ in 0.2–0.7% of the test chunks per file (190 of 41,570 in all),
  never significantly (McNemar p ≥ 0.12 per file), so the slow reproduction
  test failed in 6 of its 12 cases (each by one chunk).

## Why the Random Forest differs
Three checks separate the feature extraction from the classifier:
1. Every other model trained on the same cache gives the Mac predictions
   exactly, including gradient boosting, which is the most sensitive to
   small changes in the features (check 2).
2. Nudging every non-zero feature by one unit in the last place changes
   0 of 2,721 Random Forest predictions, 0 logistic regression and 3 gradient
   boosting predictions (16 cells). The Random Forest is not sensitive
   to tiny differences in the input.
3. The Random Forest on the same inputs (the Docker vectors, the 169 fits of
   the 40 cells with a difference), with the same scikit-learn 1.4.2 and
   numpy 2.0.2 on linux/arm64 (emulated), gives the **Mac predictions
   exactly** (0 of 7,093 differ), while linux/amd64 differs in 64.

So feature extraction (spaCy transformers, StyloMetrix) gives the same
vectors on macOS/arm64 with the Apple GPU and on Linux/amd64 with the CPU.
The Random Forest's tree building depends on the CPU architecture, not on
the operating system: a likely cause is that compiled arm64 code fuses
multiply-adds, which changes the last bits of split scores and so resolves
near-ties differently.

## Decision
- The reference environment is the Docker image on **linux/amd64**: every
  committed result is recomputed there (RF, baselines, fusion, ablations,
  importance, statistics, plots). It is also the architecture of the GitHub
  runners, so CI can check exact reproduction.
- The Mac results stay in git history (`51d1e3d`); `tools/compare_runs.py`
  reports the difference (below, and NOTES.md §26).
- The image provides the `authorship` command (an editable install of the
  mounted project). The README documents its memory and thread settings.
- Run-record checks ignore `--workers` and `--device`: they change how a
  run executes, not what it computes.

## Alternatives considered
- Keep the Mac results as the reference: they are reproducible only on arm64,
  which here means emulation; the importance analysis alone (1 h 40 min
  natively) would take days, and the slow test would fail on every machine
  available, CI included.
- Compare results with a tolerance: would hide real regressions, while an
  exact check within one architecture is achievable.
- Keep one reference per architecture: double the results to maintain, for
  differences that are not significant.

## Consequences
- Exact reproduction holds on linux/amd64 (Docker, CI, any x86_64 Linux).
  On arm64 (Apple Silicon, also with Docker there) the Random Forest results
  are reproduced statistically, not exactly, and the slow test fails for it;
  all other methods are reproduced exactly.
- For the thesis: the evaluation is reproducible across platforms for every
  method; for tree ensembles, exactly only on the same CPU architecture.
- Numbers in NOTES.md before §26 are the Mac numbers. No conclusion
  changes; the largest change in a reported mean is 0.002.
- Extraction is CPU-bound without the Apple GPU: about 4 h 50 min for both
  corpora, raw and normalized (8th-gen Core i7, 4 workers × 2 threads,
  3.8 GB). With no thread cap each worker uses all cores and extraction is
  about 5× slower; with 6 workers, 10.7 GB of memory is not enough. The
  extractor should cap the threads per worker itself (a follow-up).

## Measured effect
Random Forest predictions, Mac (`51d1e3d`) vs. Docker linux/amd64; every
other predictions file is byte-identical:

| File | Language | Chunks | Changed | Right only at `51d1e3d` (Mac) | Right only now | McNemar p | Accuracy at `51d1e3d` (Mac) | Accuracy now |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `results/feature_sets/uk_no_pos/predictions_cross_book.csv` | uk | 2569 | 7 | 2 | 4 | 0.69 | 0.6322 | 0.6329 |
| `results/feature_sets/uk_only_Grammar/predictions_cross_book.csv` | uk | 2569 | 6 | 3 | 1 | 0.62 | 0.5718 | 0.5710 |
| `results/feature_sets/uk_only_Lexical/predictions_cross_book.csv` | uk | 2569 | 4 | 2 | 1 | 1.00 | 0.5695 | 0.5691 |
| `results/feature_sets/uk_only_PartOfSpeech/predictions_cross_book.csv` | uk | 2569 | 15 | 2 | 4 | 0.69 | 0.4792 | 0.4800 |
| `results/feature_sets/uk_only_READABILITY/predictions_cross_book.csv` | uk | 2569 | 8 | 6 | 1 | 0.12 | 0.3799 | 0.3780 |
| `results/feature_sets/uk_only_Syntactic/predictions_cross_book.csv` | uk | 2569 | 10 | 1 | 6 | 0.12 | 0.4500 | 0.4519 |
| `results/normalized/predictions.csv` | en | 3800 | 28 | 10 | 11 | 1.00 | 0.7876 | 0.7879 |
| `results/normalized/predictions.csv` | uk | 3365 | 11 | 4 | 5 | 1.00 | 0.7958 | 0.7961 |
| `results/normalized/predictions_cross_book.csv` | en | 3344 | 18 | 8 | 5 | 0.58 | 0.6965 | 0.6956 |
| `results/normalized/predictions_cross_book.csv` | uk | 2569 | 19 | 3 | 8 | 0.23 | 0.6286 | 0.6306 |
| `results/predictions.csv` | en | 3800 | 20 | 8 | 6 | 0.79 | 0.7884 | 0.7879 |
| `results/predictions.csv` | uk | 3365 | 10 | 4 | 3 | 1.00 | 0.8036 | 0.8033 |
| `results/predictions_cross_book.csv` | en | 3344 | 22 | 9 | 5 | 0.42 | 0.7007 | 0.6995 |
| `results/predictions_cross_book.csv` | uk | 2569 | 12 | 5 | 5 | 1.00 | 0.6357 | 0.6357 |

Slow tests: 6 of 12 reproduction cases fail against the Mac results, 17 of 17
slow tests pass against the new reference. Statistics: of 1,443 p-values in
`results/stats/`, 3 cross 0.05, all single-length tests near the threshold
(NOTES.md §26).
