# Development plan

Approved 2026-12-21. Rebuilt from the open items NOTES.md refers to (the
original Cursor plan was never committed) and a review of the code. Steps are
done one at a time; each ships with an ADR (`docs/adr/`) and its measured
effect on the quality model (`docs/quality-model.md`).

**Renumbered 2026-12-23:** the steps are numbered in the order they are done.
The neural extractor (3) and hybrid fusion (4) come first after the pipeline,
because the hybrid claim depends on them. Corpus growth (10) moved up, before
the end-user system, because five authors are too few for strong conclusions;
the dependency refresh (9) comes just before it, so results are recomputed
once. Steps 3 to 8 are rerun when the corpus grows (step 10).

**Extended 2026-12-24:** explainable decisions (6), topic change (7) and the
strength of evidence (11, proposed) are new, so the steps after them have new
numbers again. Steps 0 to 5 keep theirs. Older commits and pull requests use
these numbers:

| Step | PR 1–3 | PR 4–7 | Now |
| ---- | -----: | -----: | --: |
| Neural extractor | 8 | 3 | 3 |
| Hybrid fusion | 9 | 4 | 4 |
| Texts the neural model has not seen | 14 | 5 | 5 |
| Explainable decisions | | | 6 |
| Topic change | | | 7 |
| Ukrainian-specific features | 13 | 6 | 8 |
| Dependency refresh | 6 | 7 | 9 |
| Corpus growth | 7 | 8 | 10 |
| Strength of evidence | | | 11 |
| Language registry | 3 | 9 | 12 |
| Presentation separated | 4 | 10 | 13 |
| Docs split | 5 | 11 | 14 |
| Model registry | 11 | 12 | 15 |
| Attribution CLI | 12 | 13 | 16 |
| Research robustness | 10 | 14 | 17 |

**Goal sharpened 2026-12-23:** the focus is the Ukrainian language. The aim
is to improve authorship attribution for Ukrainian, and to find and use what
is specific to the language (see Context). The task is attribution across
different books, not within one book. Two steps were added: the check on texts
the neural model has not seen (5) and Ukrainian-specific features (now 8,
proposed).

**Goal extended 2026-12-24:** a decision has to rest on evidence a person can
check. The system should be usable in a criminal investigation, where "the
neural network says so" is not an argument. And it has to work when the topic
changes, which is a known weak point of neural models (see Context).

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
| 6 Explainable decisions | done; the readable base costs more accuracy than allowed in advance |
| 7 Topic change | done without topic labels; a test on labelled topics needs step 10 |
| 8 Ukrainian-specific features (proposed) | todo |
| 9 Dependency refresh | todo |
| 10 Ukrainian corpus growth | todo |
| 11 Strength of evidence for investigations (proposed) | todo |
| 12 Language registry (Ukrainian primary) | todo |
| 13 Presentation separated from models | todo |
| 14 Docs split | todo |
| 15 Model registry | todo |
| 16 Attribution CLI | todo |
| 17 Research robustness | todo |

## Context

This repo is the system part of a dissertation on an authorship-attribution system **for Ukrainian texts** with a **hybrid method**: stylometry (StyloMetrix) combined with neural networks. **English is a comparison corpus only:** the same pipeline runs on it to show how the Ukrainian results relate to a well-studied language. Research focus, defaults and the end-user tool are Ukrainian-first.

**Aim:** improve authorship attribution for Ukrainian. Improvement is measured on unseen Ukrainian books (`cross_book`), against the strongest single method so far, the char n-gram SVM (mean accuracy 0.877 over the 19 lengths). The focus is on different books: an author has to be recognized in a book the system has not seen. `within_book` stays as a reference, to show how much a test inside one book overstates accuracy; decisions and claims rest on `cross_book`. Every method step states which properties of Ukrainian it relies on or has to handle.

**Two requirements on every method step:**

- **Explainability.** A decision is based on features a person can read and check, with numbers that say how strong they are. A neural model may correct such a decision, but its share is measured and shown. Accuracy gained without an explanation is reported as a cost, not only as a gain.
- **Topic change.** An investigator rarely has texts by the suspect on the same topic as the questioned text. A method is judged on topics that are new for the author too, and statistics and stylometry should make up for what the neural model loses there.

The specialization is **F2 Software Engineering**, so the contribution has two sides, and all four questions need evidence:

1. **Method:** does the hybrid (stylometry + char n-grams + neural embeddings, late fusion) beat its parts on Ukrainian, on books unseen in training? English runs the same pipeline as a reference point.
2. **Software:** which architecture and engineering decisions make such a system reproducible, extensible and usable, and how is that measured?
3. **Language (part of the method side):** which properties of Ukrainian carry an author's style, and does using them improve attribution? The two languages have different feature sets, so a higher or lower accuracy than in English is not evidence of a language property (NOTES §3.1).
4. **Explainability (method and software):** how much accuracy does a decision cost when it rests on interpretable evidence, and when is a neural correction worth its loss of explainability?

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

### 6. Explainable decisions
- **Why:** in the hybrid of step 4, shuffling the neural block changes 65% of the decisions and shuffling StyloMetrix 2% (ADR 0026), so most decisions rest on something nobody can read.
- **Interpretable base:** character n-grams with a linear SVM and StyloMetrix decide first. Both can be read: the SVM has a weight for every n-gram and author, and StyloMetrix has named grammatical features.
- **Neural model as a correction:** it may change the decision of the base, and the share of the result that comes from it is reported for every text. This follows "residualized similarity" (Zeng et al., [arXiv:2510.05362](https://arxiv.org/abs/2510.05362)): a neural model predicts the error of an interpretable one. On their Russian data it reached an AUC of 0.76, against 0.74 for the neural model and 0.65 for the interpretable one alone; on the three English sets it was 0.01–0.04 below the neural model.
- **When to correct:** a rule on text length or on the confidence of the base, chosen on the training books only. The test books of step 4 have been looked at, so a new rule is confirmed on the books added in step 10.
- **What the user sees:** the n-grams and grammatical features that point to the chosen author and against the second one, with example passages from the known texts, and a mark when the neural model changed the answer.
- **Is the explanation true?** Remove the features it names from the text and check that the decision weakens more than after removing random ones. An explanation that fails this is not shown.
- **Evidence:** `cross_book` accuracy and macro-F1 of the base alone, the base with the correction, and the hybrid of step 4; the share of decisions explained by the base; the removal test; calibration of the probabilities.
- **Result (ADR 0028):** every decision is now an exact sum over n-grams, StyloMetrix features and the neural model, and 70% of them do without the neural model. Accuracy is 0.883, against 0.897 for the hybrid; 0.01 was the loss accepted in advance, so the goal is not met. The base is weaker than n-grams alone (0.858 against 0.877), because StyloMetrix does not carry over to new books. On long texts the rule corrects too rarely.

### 7. Topic change
- **Hypothesis:** the neural model loses more than n-grams and grammatical features when an author writes about something new, and combining them reduces the loss. English work supports the first half: when topics were swapped between authors, pre-trained models gave 34–47% of the texts to an author who had written on that topic in training, character n-grams 23%, and stylometric features with part-of-speech n-grams 12% (Altakrori et al., [arXiv:2104.08530](https://arxiv.org/abs/2104.08530)). It has not been tested here for Ukrainian.
- **N-grams carry topic too:** they contain names and content words. The features of style that do not depend on the topic are function words, endings, parts of speech and syntax. So this is where StyloMetrix may earn its place in the hybrid, which it did not in steps 4 and 5.
- **Data:** a topic label per text. The columns of step 5 are the first candidate, because each author has 29 to 79 texts per period; the books have a genre label only. Labels are checked by hand on a sample.
- **Tests:** (1) hold out a topic: no training text of any author shares the topic of the test text; (2) swap topics between authors, as in the paper above, and count the errors that follow the topic; (3) the same splits with a random assignment of topics, as the reference.
- **Improvements to compare:** n-grams with content words and names masked (only function words, endings and punctuation stay), StyloMetrix without its lexical groups, part-of-speech n-grams, and fusion weights learned on held-out topics.
- **Risk:** an author's topics and style are tied together, and too few authors may share topics. If the columns do not allow the test, it moves after step 10, where topics become a criterion for choosing texts.
- **Evidence:** the loss of accuracy and macro-F1 from known to new topics per method, with intervals over whole texts; the share of errors that follow the topic.
- **Result (ADR 0029):** the columns do not allow a test on labelled topics, because no topic has enough texts by all five authors. Instead, every text is tested with training texts close to it in topic or far from it. When the topic misleads, the char SVM falls from 0.925 to 0.577, the neural model from 0.967 to 0.777 and StyloMetrix from 0.842 to 0.717. The hypothesis that the neural model loses more than n-grams is not confirmed: the order depends on how likeness is measured. N-grams without the stems of content words fall only from 0.923 to 0.801 and cost nothing on mixed topics, so they are proposed for the readable base of step 6. StyloMetrix does not raise the accuracy of the hybrid.
- **Left for step 10:** topics as labels, the same ones for several authors (at least 15 texts per author and topic), and fusion weights learned on held-out topics.

### 8. Ukrainian-specific features (proposed)
- **What is covered:** StyloMetrix already counts the seven cases, vocative included, verb aspect, future forms, and diminutives. First measure which of these carry the attribution, per author and length (`interpretation.py`).
- **Candidates it does not count,** where Ukrainian gives a writer a choice of form:
  - euphonic variants: у/в, і/й, з/із/зі, and the particles би/б, же/ж;
  - endings: dative -ові/-еві or -у/-ю, infinitive -ти or -ть, reflexive -ся or -сь;
  - word order, which is freer than in English: the order of subject, verb and object;
  - spelling and dialect: ґ/г, and Franko's Galician forms (ADR 0010 keeps them).
- **Risks:** character n-grams already see many of these forms, so the gain over the char SVM may be small. And an editor or a later orthography may have set these forms, not the author. Compare editions of one work where they exist, and report each group with and without the affected features.
- Built as a new extractor behind the `Extractor` protocol, so it can join the fusion as its own block. These features are interpretable and mostly independent of the topic, so they belong to the base of step 6 and are tested on the topic splits of step 7.
- **Evidence:** `cross_book` accuracy and macro-F1 by length against the char SVM and the hybrid of step 4, with the tests of ADR 0009; an ablation per group.

## Phase 3: A larger Ukrainian corpus

### 9. Dependency refresh (security vs. reproducibility trade-off, its own ADR)
- Try scikit-learn ≥1.5 and Python 3.12. The slow reproduction test decides: update the lock, or rerun the results and record the trade-off.

### 10. Ukrainian corpus growth
- The Ukrainian corpus (0.7M words, 3 cross-book rounds) is smaller than the English one (2.6M words, 4 rounds), and NOTES §3.1 lists confounds (genre mix, fewer test chunks at long lengths).
- Add Ukrainian authors and books from Wikisource through `corpus/books.py` and the existing downloader, with genre metadata. The goal is ≥4 books per author and more authors, giving the 15-candidate pool that §8's author draws need.
- Every text gets a topic label, and authors are chosen so that some share topics (step 7): at least two topics with 15 or more texts by each of five or more authors.
- Remove what an editor or a website wrote. The explanations of step 6 found it: three of the five Lesia Ukrainka texts end with notes on the edition or a licence line (two of them are short stories of about 1,000 words each), and footnote marks (↑) are n-grams of other authors.
- New `corpus_version`; rerun the Ukrainian results.

### 11. Strength of evidence for investigations (proposed)
- **Why:** the experiments choose one of five known authors. In an investigation the true author may not be among the suspects, and an expert reports how strongly the text supports one version against the other, not a name.
- **Method:** a likelihood ratio: how much more probable the similarity is if the suspect wrote the text than if somebody else did. It needs many other authors for comparison, so it comes after step 10. The system may also answer "not enough evidence".
- **Validation:** under the conditions of a case, above all different topics, lengths and genres. In forensic text comparison, tests on other conditions gave a misleading picture ([MDPI Languages 9(2):47](https://www.mdpi.com/2226-471X/9/2/47)). Measure: the log-likelihood-ratio cost (Cllr), with the share of wrong and misleading results.
- **To find out:** what the Ukrainian methodology of forensic authorship examination (авторознавча експертиза) requires: minimum length, comparison samples, wording of conclusions. This needs an expert or the official methodology, not only articles.
- **Limit to state:** the system supports an expert and does not replace one. It is not validated for use in court until this step has been done on realistic texts.

## Phase 4: From experiment to system (Ukrainian)

### 12. Language registry: Ukrainian primary, English comparison
- 49 `"en"`/`"uk"` literals across 13 files, plus a hard-coded `corpus.CORPORA`, become a `Language` registry (code, role `primary`/`comparison`, dataset folder, spaCy model, StyloMetrix language, books, normalization).
- Ukrainian-only work (the neural extractor, the tool, ablations) runs without English. English joins explicitly (`--with-comparison` or the configs that produce comparison figures).
- Ukrainian becomes the default of every command.

### 13. Presentation separated from models (separation of concerns)
- Move the Ukrainian plot labels out of `models.METHODS` into `plotting.py`. Ukrainian stays the default label set (thesis figures byte-identical), with English labels optional.

### 14. Docs split
- NOTES.md (1,235 lines) becomes `docs/results.md` (Ukrainian results first, English comparison after), `docs/setup.md` and `docs/changelog.md`, with the ADRs alongside. Add `docs/PLAN.md` holding this plan.

### 15. `model-registry`
- `authorship train`: fit and save the final Ukrainian models (method, length), each with its extractor version, corpus version and settings. Store them in `results/models/` (git-ignored) and register them through `tracking.py` (still the only MLflow importer).
- ADR: versioning and traceability, so a deployed model can be traced back to its data and code.

### 16. Attribution CLI (the end-user system)
- `authorship attribute FILE [--method hybrid]`, Ukrainian by default: normalizes and chunks the text, extracts features with the registered model's extractor spec, and prints the author ranking with probabilities and the explanation of step 6: the features behind the decision (Ukrainian names), example passages, and the share of the neural model.
- Built as a function in a new `authorship/service.py` layer that the CLI calls. A future API or UI plugs into the same function. Only the extension point is documented here (ADR); it is not built.

## Phase 5: Robustness

### 17. Research robustness (NOTES §8, Ukrainian-first)
- Several classifier seeds and resampled chunk subsets reported as variance.
- Several 5-author draws from the enlarged Ukrainian pool (needs steps 10 and 12).
- A Wilcoxon test per length, UK vs. EN, for the comparison chapter.

## Dissertation artifacts this produces
- Architecture views: layers (already in `papers/…/architecture_layers.png`), components, data flow (Ukrainian corpus → normalization → chunks → extractors → cache → models/fusion → evaluation/stats → registry → CLI), and deployment.
- The ADR set, a decisions → quality-attributes matrix, and before/after `se-quality` tables per step.
- Method results: the hybrid vs. its components on Ukrainian, by length and mode, with statistical tests; English as the comparison.

## Verification (every step)
- `ruff`, `mypy`, fast `pytest` (fixed-seed and architecture tests) locally and in CI.
- `pytest -m slow` before and after steps 2, 9, 12 and 13: the committed results must be reproduced. Steps 4 and 10 intentionally change results; rerun and record them.
- Step 1: `pip install -e .` in a fresh venv, then `authorship experiment --config configs/experiment/main.yaml --lengths 100` gives the same CSV as `python experiment.py …`.
- Steps 3, 4, 6, 7, 15 and 16: new tests on the synthetic corpus (stub encoder for the neural extractor, saving and loading models, `attribute` end to end on a Ukrainian sample).
- Each step ships with its ADR and its `se-quality` report.
