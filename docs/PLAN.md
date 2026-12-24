# Development plan

Approved 2026-12-21. Rebuilt from the open items NOTES.md refers to (the
original Cursor plan was never committed) and a review of the code. Steps are
done one at a time; each ships with an ADR (`docs/adr/`) and its measured
effect on the quality model (`docs/quality-model.md`).

**Renumbered 2026-12-23:** the steps are numbered in the order they are done.
The neural extractor (3) and hybrid fusion (4) come first after the pipeline,
because the hybrid claim depends on them. Corpus growth (8) moved up, before
the end-user system, because five authors are too few for strong conclusions;
the dependency refresh (7) comes just before it, so results are recomputed
once. Steps 3 to 6 are rerun when the corpus grows (step 8).

Commit messages and pull requests up to PR 3 use the old numbers:

| Old | 0.1–2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
| --- | ----- | - | - | - | - | - | - | - | -- | -- | -- | -- | -- |
| New | same | 9 | 10 | 11 | 7 | 8 | 3 | 4 | 14 | 12 | 13 | 6 | 5 |

**Goal sharpened 2026-12-23:** the focus is the Ukrainian language. The aim
is to improve authorship attribution for Ukrainian, and to find and use what
is specific to the language (see Context). The task is attribution across
different books, not within one book. Two steps are new: 5 (check on texts the
neural model has not seen) and 6 (Ukrainian-specific features, proposed).

## Progress

| Step | Status |
| ---- | ------ |
| 0.1 Quality model | done |
| 0.2 `se-quality` tool | done |
| 0.3 Retroactive ADRs | done |
| 0.4 CI and repo hygiene | done |
| 1 Installable package, one CLI | done |
| 1a Reference environment (Docker, linux/amd64) | done |
| 1b Feature cache as release assets | done |
| 2 One classification pipeline | done |
| 3 Neural extractor (Modern-LiBERTa) | done |
| 4 Hybrid fusion | done; the success criterion is not met yet |
| 5 Check on texts the neural model has not seen | done with a provisional list of authors |
| 6 Ukrainian-specific features (proposed) | todo |
| 7 Dependency refresh | todo |
| 8 Ukrainian corpus growth | todo |
| 9 Language registry (Ukrainian primary) | todo |
| 10 Presentation separated from models | todo |
| 11 Docs split | todo |
| 12 Model registry | todo |
| 13 Attribution CLI | todo |
| 14 Research robustness | todo |

## Context

This repo is the system part of a dissertation on an authorship-attribution system **for Ukrainian texts** with a **hybrid method**: stylometry (StyloMetrix) combined with neural networks. **English is a comparison corpus only:** the same pipeline runs on it to show how the Ukrainian results relate to a well-studied language. Research focus, defaults and the end-user tool are Ukrainian-first.

**Aim:** improve authorship attribution for Ukrainian. Improvement is measured on unseen Ukrainian books (`cross_book`), against the strongest single method so far, the char n-gram SVM (mean accuracy 0.877 over the 19 lengths). The focus is on different books: an author has to be recognized in a book the system has not seen. `within_book` stays as a reference, to show how much a test inside one book overstates accuracy; decisions and claims rest on `cross_book`. Every method step states which properties of Ukrainian it relies on or has to handle.

The specialization is **F2 Software Engineering**, so the contribution has two sides, and all three questions need evidence:

1. **Method:** does the hybrid (stylometry + char n-grams + neural embeddings, late fusion) beat its parts on Ukrainian, on books unseen in training? English runs the same pipeline as a reference point.
2. **Software:** which architecture and engineering decisions make such a system reproducible, extensible and usable, and how is that measured?
3. **Language (part of the method side):** which properties of Ukrainian carry an author's style, and does using them improve attribution? The two languages have different feature sets, so a higher or lower accuracy than in English is not evidence of a language property (NOTES §3.1).

The original Cursor plan was never committed. NOTES.md refers to its open items by ID (`neural-embeddings`/`neural-fusion`, Modern-LiBERTa, `model-registry`, the attribution tool, `se-quality`), and this plan rebuilds it from them plus a fresh code review. Order: see Progress. The tool is a CLI for now; an API and UI are future work and appear in the plan only as an architectural extension point.

**The rule that ties the two sides together:** every step is a software decision with a written rationale (an ADR) and a measured effect on a quality attribute. The thesis then reports decision → quality attribute → metric before and after.

## Phase 0: Measurement and decision record (do first, since everything after uses it)

### 0.1 Quality model
- `docs/quality-model.md`: the ISO/IEC 25010 attributes this system targets, each with a scenario and a metric:
  - **Modifiability:** "add an extractor, classifier or fusion block" → files and lines changed outside the new module (`se-quality`).
  - **Reproducibility:** "rerun a committed result from its config" → byte-identical CSVs; a run record with commit, corpus version, extractor version and packages.
  - **Testability:** coverage, fast-test runtime, fixed-seed regression test.
  - **Performance efficiency:** extraction throughput on the Ukrainian transformer (parse-once speedup, NOTES §20), memory per worker.
  - **Maintainability:** layer violations (`tests/test_architecture.py`), coupling, mypy/ruff clean.
  - **Usability (tool):** steps from a raw Ukrainian text to an explained prediction.

### 0.2 `se-quality` tool
- `tools/se_quality.py`: for a git range it reports files and lines touched inside and outside the new module (what NOTES §25 did by hand), the import graph and layer check (reusing `tests/test_architecture.py`'s layer table), coverage (`pytest-cov`) and test counts.
- The output is a markdown table added to each step's changelog entry.

### 0.3 Architecture Decision Records
- `docs/adr/NNNN-*.md` (context, decision, alternatives, consequences, measured effect).
- Write the past decisions retroactively from NOTES.md: versioned feature cache (§10), saved splits and overlap exclusion (§12; the reprinted Vynnychenko stories), run records (§15), Ukrainian text normalization (§18: apostrophes, ї/ґ, Galician spelling), parse each book once (§20), hash-pinned lock (§21), YAML configs (§22), layered package and the `Extractor` protocol (§23), MLflow as an index (§24), late fusion (§25).
- Every later step adds its own ADR.

### 0.4 CI and repo hygiene
- `.github/workflows/ci.yml`: `ruff`, `mypy`, fast `pytest` with coverage, `pip-audit` and the `se-quality` report. Cache pip; use a CPU torch wheel if needed.
- Add `LICENSE`, `CITATION.cff`, and a README rewritten Ukrainian-first: the goal, the Ukrainian results figure, English as comparison.

## Phase 1: Architecture improvements (each one is an ADR plus a before/after metric)

### 1. Installable package, one CLI (deployability, usability)
- `pyproject.toml` gets a build system, dependencies and `[project.scripts] authorship = "authorship.cli:main"`.
- `authorship/cli.py` adds subcommands that reuse each script's `build_parser()`/`main()`.
- The root scripts stay as shims, so the README, configs and run records stay valid.

### 2. One classification pipeline (modifiability)
- `runs/experiment.py` (Random Forest) and `runs/baselines.py` (every other model) duplicate the language × mode × length loop. Make `baselines.run_length` the single path, with feature selection, and keep the output paths.
- Metric: lines removed, and the cost of adding a method (now one `models.METHODS` entry, ablations included).

## Phase 2: The hybrid method for Ukrainian (core of the dissertation)

### 3. Neural extractor (`neural-embeddings`, Modern-LiBERTa)
- `authorship/extractors/neural.py` implements the `Extractor` protocol (`extractors/base.py`). It produces mean-pooled chunk embeddings from Modern-LiBERTa, with long chunks windowed to the model's context.
- A multilingual or English encoder runs only for the English comparison, as an optional spec entry.
- It reuses `cache.fill` (workers, resume, versioned cache) unchanged. **SE evidence:** the `se-quality` diff must show only the new module, a spec and a registry entry, which validates the `Extractor`-protocol ADR.
- Brings `transformers` back and rebuilds both locks.

### 4. Hybrid fusion (`neural-fusion`)
- The neural block becomes a third entry in `models.FUSION_BLOCKS`; add a `neural_logreg` entry to `METHODS`.
- Evaluation on Ukrainian: accuracy and macro-F1 by length, `stats.py compare`/`friedman` against char SVM, StyloMetrix and the 2-block fusion, plus the oracle gap (NOTES §25: StyloMetrix gave no gain over the char SVM in Ukrainian, with about 4 points of oracle room). The stacking collapse on Ukrainka (§25) is a known risk to report.
- Interpretability: which StyloMetrix UK groups (Grammar, Lexical, READABILITY) still explain the decisions (`interpretation.py`).
- Run once on English for comparison: not possible, because the encoder is Ukrainian only.
- **Result (ADR 0026):** 0.897 on unseen books against 0.877 for the char SVM (p = 0.012). StyloMetrix adds no accuracy. Macro-F1 is below the best single block at 500–900 and 1500–3000 words, so the success criterion is not met.
- **SE evidence:** cost of adding the block (it should not touch `fusion.py`), extraction time and memory per extractor, and the accuracy vs. cost trade-off.

### 5. Check on texts the neural model has not seen
- **Why:** Modern-LiBERTa was pre-trained on web crawls and a corpus with fiction, so it has probably read some of the public-domain books used here, test books included (ADR 0025). Its accuracy on them may be too high.
- **Texts:** Ukrainian, not necessarily books: columns, blogs, essays, stories. The test texts are first published after 2025-05-30, when the model's weights were uploaded, so it cannot have read them. Several authors, several texts each, one author per text.
- **Split by whole text:** no text gives chunks to both training and test, as in `cross_book`. The lengths are those the texts allow.
- **Control:** texts by the same authors from before the model's data was collected, with the same method. If the neural model's lead over StyloMetrix, or its gap to the char SVM, is the same on old and new texts, prior reading does not explain it. The char SVM has no pre-training at all, and StyloMetrix takes only grammatical tags from its pre-trained parser.
- **Direct check:** the model's training corpus (Kobza) is public; look up passages of the books in it, to say which ones it contains.
- **To watch:** authors with a fixed topic (the split should mix topics), texts written or edited with AI, and republished older texts. Copyrighted texts are not committed; the manifest keeps the link, date and checksum.
- **Evidence:** accuracy and macro-F1 of the char SVM, StyloMetrix, neural and hybrid on old and new texts, with the tests of ADR 0009, and an ADR that updates the threat to validity in ADR 0025.
- **Result (ADR 0027):** on 558 columns by five authors the neural model is as accurate on texts it cannot have read (0.966) as on texts it has read (0.963). Its margin over the char SVM does not change significantly (−0.014, p = 0.20; 0.000 for the four authors of one magazine). Kobza lists 9 of the 22 Ukrainian books. The list of authors is provisional and lives in `configs/unseen/columns.yaml`.

### 6. Ukrainian-specific features (proposed)
- **What is covered:** StyloMetrix already counts the seven cases, vocative included, verb aspect, future forms, and diminutives. First measure which of these carry the attribution, per author and length (`interpretation.py`).
- **Candidates it does not count,** where Ukrainian gives a writer a choice of form:
  - euphonic variants: у/в, і/й, з/із/зі, and the particles би/б, же/ж;
  - endings: dative -ові/-еві or -у/-ю, infinitive -ти or -ть, reflexive -ся or -сь;
  - word order, which is freer than in English: the order of subject, verb and object;
  - spelling and dialect: ґ/г, and Franko's Galician forms (ADR 0010 keeps them).
- **Risks:** character n-grams already see many of these forms, so the gain over the char SVM may be small. And an editor or a later orthography may have set these forms, not the author. Compare editions of one work where they exist, and report each group with and without the affected features.
- Built as a new extractor behind the `Extractor` protocol, so it can join the fusion as its own block.
- **Evidence:** `cross_book` accuracy and macro-F1 by length against the char SVM and the hybrid of step 4, with the tests of ADR 0009; an ablation per group.

## Phase 3: A larger Ukrainian corpus

### 7. Dependency refresh (security vs. reproducibility trade-off, its own ADR)
- Try scikit-learn ≥1.5 and Python 3.12. The slow reproduction test decides: update the lock, or rerun the results and record the trade-off.

### 8. Ukrainian corpus growth
- The Ukrainian corpus (0.7M words, 3 cross-book rounds) is smaller than the English one (2.6M words, 4 rounds), and NOTES §3.1 lists confounds (genre mix, fewer test chunks at long lengths).
- Add Ukrainian authors and books from Wikisource through `corpus/books.py` and the existing downloader, with genre metadata. The goal is ≥4 books per author and more authors, giving the 15-candidate pool that §8's author draws need.
- New `corpus_version`; rerun the Ukrainian results.

## Phase 4: From experiment to system (Ukrainian)

### 9. Language registry: Ukrainian primary, English comparison
- 49 `"en"`/`"uk"` literals across 13 files, plus a hard-coded `corpus.CORPORA`, become a `Language` registry (code, role `primary`/`comparison`, dataset folder, spaCy model, StyloMetrix language, books, normalization).
- Ukrainian-only work (the neural extractor, the tool, ablations) runs without English. English joins explicitly (`--with-comparison` or the configs that produce comparison figures).
- Ukrainian becomes the default of every command.

### 10. Presentation separated from models (separation of concerns)
- Move the Ukrainian plot labels out of `models.METHODS` into `plotting.py`. Ukrainian stays the default label set (thesis figures byte-identical), with English labels optional.

### 11. Docs split
- NOTES.md (1,235 lines) becomes `docs/results.md` (Ukrainian results first, English comparison after), `docs/setup.md` and `docs/changelog.md`, with the ADRs alongside. Add `docs/PLAN.md` holding this plan.

### 12. `model-registry`
- `authorship train`: fit and save the final Ukrainian models (method, length), each with its extractor version, corpus version and settings. Store them in `results/models/` (git-ignored) and register them through `tracking.py` (still the only MLflow importer).
- ADR: versioning and traceability, so a deployed model can be traced back to its data and code.

### 13. Attribution CLI (the end-user system)
- `authorship attribute FILE [--method hybrid]`, Ukrainian by default: normalizes and chunks the text, extracts features with the registered model's extractor spec, and prints the author ranking with probabilities and the most influential stylometric groups (Ukrainian group names).
- Built as a function in a new `authorship/service.py` layer that the CLI calls. A future API or UI plugs into the same function. Only the extension point is documented here (ADR); it is not built.

## Phase 5: Robustness

### 14. Research robustness (NOTES §8, Ukrainian-first)
- Several classifier seeds and resampled chunk subsets reported as variance.
- Several 5-author draws from the enlarged Ukrainian pool (needs steps 8 and 9).
- A Wilcoxon test per length, UK vs. EN, for the comparison chapter.

## Dissertation artifacts this produces
- Architecture views: layers (already in `papers/…/architecture_layers.png`), components, data flow (Ukrainian corpus → normalization → chunks → extractors → cache → models/fusion → evaluation/stats → registry → CLI), and deployment.
- The ADR set, a decisions → quality-attributes matrix, and before/after `se-quality` tables per step.
- Method results: the hybrid vs. its components on Ukrainian, by length and mode, with statistical tests; English as the comparison.

## Verification (every step)
- `ruff`, `mypy`, fast `pytest` (fixed-seed and architecture tests) locally and in CI.
- `pytest -m slow` before and after steps 2, 7, 9 and 10: the committed results must be reproduced. Steps 4 and 8 intentionally change results; rerun and record them.
- Step 1: `pip install -e .` in a fresh venv, then `authorship experiment --config configs/experiment/main.yaml --lengths 100` gives the same CSV as `python experiment.py …`.
- Steps 3, 4, 12 and 13: new tests on the synthetic corpus (stub encoder for the neural extractor, saving and loading models, `attribute` end to end on a Ukrainian sample).
- Each step ships with its ADR and its `se-quality` report.
