# `nlp-author-attribution` (formerly `text_length_stylometrix/`, `text_length_2/`) — developer notes

Captured 2026-04-24. These are the non-obvious things discovered while
building the experiment, so they don't have to be re-discovered next time.

---

## 1. What the experiment does (in one paragraph)

For each of two languages (English, Ukrainian), split each author's corpus
into non-overlapping whitespace-token windows of length L ∈ {100, 250, 500,
750, 1000, 1500, 2000, 2500, 3000}; cap per-author samples at 40; run
`StyloMetrix` to get interpretable stylometric vectors; classify with
`RandomForestClassifier(n_estimators=300, random_state=42)` under stratified
5-fold CV; log per-fold accuracy; plot mean ± 1 std band for EN and UK on the
same axes. No stylometric logic is implemented in this project — we only
glue StyloMetrix + sklearn + a downloader together.

---

## 2. Final results (5-fold CV, 5 authors per language)

| length | EN mean | EN std | UK mean | UK std |
| -----: | ------: | -----: | ------: | -----: |
|    100 |   0.555 |  0.048 |   0.520 |  0.033 |
|    250 |   0.660 |  0.076 |   0.700 |  0.092 |
|    500 |   0.785 |  0.074 |   0.825 |  0.056 |
|    750 |   0.850 |  0.053 |   0.855 |  0.048 |
|   1000 |   0.835 |  0.072 |   0.899 |  0.068 |
|   1500 |   0.915 |  0.058 |   0.941 |  0.023 |
|   2000 |   0.935 |  0.045 |   0.948 |  0.013 |
|   2500 |   0.955 |  0.032 |   0.957 |  0.051 |
|   3000 |   0.955 |  0.011 |   0.974 |  0.042 |

Chance for 5 balanced classes is 0.20. Key shape: steep rise up to ~500–750
words, plateau at ~0.95 from ~2000 words onward. Both languages track very
closely; the small UK edge at long L is within one std.

---

## 3. Interpretation rules-of-thumb (for the dissertation write-up)

- **Don't claim "Ukrainian is better for stylometry."** The gap is within
  noise (1–6 pp, with per-fold stds of 3–9 pp, no per-length paired test
  would be significant). See §3.1 for the real reasons the curves differ.
  Now tested (§16): in `cross_book` English is higher over the 19 lengths
  (Wilcoxon p = 0.0002), but at no single length after Holm correction; in
  `within_book` there is no significant difference.
- **What this experiment _does_ support**: StyloMetrix + RF is a strong
  length-dependent baseline in both languages; ~500–750 words is the
  minimum for usable accuracy (>0.8); ~2000+ words saturates; the shape
  is essentially language-agnostic.
- **Why "matched design" is hard**: different authors, different genre mix,
  different source-pipeline artifacts, different spaCy models, different
  StyloMetrix feature sets per language. See §3.1.

### 3.1 Confounds that could explain the small UK–EN gap

1. **Different author sets / genre spread.** Our EN set is mostly 19th-c.
   novelists (Austen, Dickens, Twain, Doyle, Wells — some share Victorian
   narrative conventions). Our UK set spans drama (Ukrainka), realist novel
   (Franko, Nechui), impressionist short fiction (Kotsiubynsky) and
   modernist prose (Vynnychenko). Wider genre spread → easier classification,
   but the classifier is learning _genre_, not purely authorship.
2. **Dataset-size imbalance at long L.** Ukrainka has ~40k words, so at
   L=3000 UK only gets 156 samples vs. EN's 200. Fewer test-fold items →
   higher variance; notice UK's std jumps from 0.013 at L=2000 to 0.042 at
   L=3000.
3. **Source artifacts.** Gutenberg is uniform plain text. Wikisource texts
   come from different editions (1920s, 1950s, post-1990 orthographies) and
   may carry edition-specific footnote markers, chapter-heading patterns,
   etc. Even after BS4 stripping, those non-stylistic fingerprints can leak.
4. **Different feature spaces.** `en_core_web_trf` vs. `uk_core_news_trf`
   expose different POS tag sets and StyloMetrix exposes a different metric
   suite per language. The classifier is _not_ solving the same problem
   twice.
5. **Morphological density** (real but modest). Ukrainian is fusional
   (case, gender, number, aspect), so each token carries more structural
   signal — in principle helpful at short L, but our L=100 data actually
   has EN ahead, so this alone doesn't explain the curves.

---

## 4. Dependency / install hell — the working recipe

StyloMetrix + spaCy + numpy + macOS 15 / Darwin 25 / Python 3.11 has a
non-trivial compatibility graph. What finally worked:

```
spacy==3.8.14
spacy[transformers]
scikit-learn==1.4.2
pandas==2.2.2
numpy==2.0.2
matplotlib==3.8.4
requests==2.32.3
tqdm==4.66.4
beautifulsoup4==4.12.3
pyarrow==16.1.0
spacy-syllables==3.0.2
spacymoji==3.1.0
emoji==2.15.0
colorama==0.4.6
pexpect==4.9.0
regex==2026.4.4
typer>=0.12
# and then:
pip install --no-deps stylo-metrix==0.1.9.1
python -m spacy download en_core_web_trf
python -m spacy download uk_core_news_trf
```

### Things that bit us (so you don't repeat them)

- **`morfeusz2` hard-depends on apt** → `pip install stylo-metrix` refuses
  to install on macOS. We don't need Polish, so install StyloMetrix with
  `--no-deps` and install its _other_ deps manually.
- **numpy 1.26.x segfaults on macOS 15+** inside `_mac_os_check` (called
  from `np.polynomial.polyfit`) at import time. Going to **numpy 2.0.2**
  fixes it.
- **thinc 8.2.x is not numpy-2-compatible** (`dtype size changed, may
indicate binary incompatibility`). Fix: upgrade spaCy to 3.8.x which
  pulls in thinc 8.3+. spaCy 3.8 is API-compatible with 3.7 for the bits
  StyloMetrix uses, even though StyloMetrix's own `requirements.txt`
  pins spacy==3.7.2 — ignore that pin, it's overly strict.
- **`typer 0.9.x` + modern `click` → `TypeError: Secondary flag is not
valid for non-boolean flag`** on `python -m spacy download ...`. Fix:
  `pip install 'typer>=0.12'`.
- **`ModuleNotFoundError: No module named 'regex'`** when importing
  StyloMetrix — StyloMetrix's English metrics module does
  `import regex` directly and it's not declared as a transitive dep when
  you install with `--no-deps`. Fix: `pip install regex`.
- **StyloMetrix README has a typo**: `uk_core_web_trf` — the real spaCy
  package is `uk_core_news_trf`. StyloMetrix's source uses the correct
  name, but to be safe we load the model ourselves and pass the `nlp`
  object: `sm.StyloMetrix(lang='ukr', nlp=nlp)`.
- **Language code mismatch**: spaCy model name uses `uk_*`, but
  StyloMetrix's `lang=` param for Ukrainian is the ISO-639-2 `'ukr'`, not
  `'uk'`. Mapping in `experiment.py`:
  `{"en": "en", "uk": "ukr"}`.
- **matplotlib default backend SIGABRT on macOS** when `plot.py` runs from
  a non-GUI shell. Fix: set `MPLBACKEND=Agg` and call
  `matplotlib.use("Agg", force=True)` _before_ `import matplotlib.pyplot`.

### Rough runtimes (Apple Silicon, M-series, this env)

- EN feature extraction (200 docs per length × 9 lengths): ~25 min total
  for the heaviest en_core_web_trf transformer pipeline.
- UK feature extraction (uk_core_news_trf): ~25 min total too, but faster
  per doc at short L (7–8 it/s) and slower at long L (~1.5 s/doc at L=2000
  because of pymorphy3 inflection lookups).
- Loading each transformer model takes ~5 s and ~500 MB RAM.
- Parquet feature caches make re-runs of the classifier near-instant.

---

## 5. Corpus sourcing — what worked and what didn't

### English — Project Gutenberg (easy)

- Plain-text URL pattern: `https://www.gutenberg.org/cache/epub/<ID>/pg<ID>.txt`.
- Strip the two boilerplate sentinels:
  `*** START OF (THE|THIS) PROJECT GUTENBERG EBOOK ... ***` /
  `*** END OF (THE|THIS) ... ***`. Our regexes: case-insensitive, multiline.
- 5 authors × 3–5 books each → all well above 120k words/author.

### Ukrainian — Wikisource (much harder, collected quirks below)

- Use the MediaWiki parse API:
  `https://uk.wikisource.org/w/api.php?action=parse&page=<TITLE>&format=json&prop=text&formatversion=2`.
- **Subpage enumeration** via `list=allpages&apprefix=<TITLE>/`. Many works
  are TOC pages with actual chapters as subpages. Our downloader recurses
  through _direct_ children only, then compares own-page text vs. joined
  children; whichever has more tokens wins (single-page works keep their
  own text; multi-chapter works get children).
- **Disambiguation pages look like real pages** until you fetch them —
  their `.mw-parser-output` has ~80 words of "this title may refer to…".
  Solution: always prefer edition-specific subpaths, e.g.
  `Твори (Коцюбинський, 1955)/2/Тіні забутих предків` rather than the
  top-level `Тіні забутих предків`.
- **Rate-limiting (HTTP 429)** is aggressive. We set
  `WIKISOURCE_DELAY = 0.8 s` between requests and wrap `_safe_get` with
  exponential backoff on {429, 502, 503, 504}, honoring `Retry-After`.
- **Allow-listed hosts + size caps** on `_safe_get` (20 MB/response,
  30 s timeout, https-only, host in {gutenberg.org, uk.wikisource.org}) —
  don't skip this, it prevents a runaway response exhausting memory.
- **Prose extraction**: inside `div.mw-parser-output`, keep text of
  `<p>, <h2>, <h3>, <h4>, <li>`; drop `table`, `div.noprint`,
  `sup.reference`, `span.mw-editsection`, `div.toc`, `script`, `style`,
  `div.ws-noexport`, `div.mw-indicators`. Without these drops you pick up
  chapter-number navigation menus.
- **Natural sort for subpages**: Wikisource uses Roman numerals (I, II,
  III) and Arabic in the same tree. We sort with a regex that recognises
  both so "Розділ X" comes after "Розділ IX" instead of before.

### UK author corpus sizes we ended up with

| author       |   words | chunks @ L=3000 |
| ------------ | ------: | --------------: |
| franko       | 207 084 |  69 (capped 40) |
| vynnychenko  | 203 541 |  67 (capped 40) |
| nechui       | 152 204 |  50 (capped 40) |
| kotsyubynsky |  70 667 |              23 |
| ukrainka     |  39 593 |              13 |

Ukrainka is the tight constraint. StratifiedKFold still works with 13
samples in a class (2–3 per fold), but expect higher variance at long L.

### Author & work list (copy-pastable)

EN (Project Gutenberg IDs):

- Jane Austen: 1342 (Pride and Prejudice), 158 (Emma), 161 (Sense and Sensibility), 141 (Mansfield Park)
- Mark Twain: 74, 76, 86, 1837, 3176
- Charles Dickens: 98, 1400, 730, 766
- Arthur Conan Doyle: 1661, 834, 2852, 2097, 244
- H. G. Wells: 35, 36, 5230, 159, 1013

UK (Wikisource titles — edition-specific, verified working):

- Franko: `Твори (Франко, 1956–1962)/13/Захар Беркут`,
  `Перехресні стежки (19??)`, `Борислав сміється (1922)`
- Ukrainka: `Лісова пісня`, `Бояриня (1918)`, `Талант (192?)`,
  `Коні не винні (19??)`
- Nechui: `Хмари (Іван Нечуй-Левицький)`, `Микола Джеря (1926)`
- Kotsyubynsky: `Твори (Коцюбинський, 1955)/…` (6 works, see `books.py`)
- Vynnychenko: `Вибрані твори (Винниченко, 1927, ДВУ)`,
  `Твори (Винниченко, 1929)/3`, `Твори (Винниченко, 1930)/1`

---

## 6. Pipeline design decisions (and why)

- **Deterministic seed = 42** everywhere (chunk shuffle, RF, StratifiedKFold)
  so re-runs and plots are reproducible and auditable.
- **Non-overlapping windows** (not sliding) to avoid sample leakage across
  CV folds. Remainders at the end of each author's stream are dropped.
- **Per-author cap of 40 samples** for class balance and bounded runtime.
  The selection is a seeded shuffle of all available chunks, then the first
  40 (sorted), so the particular 40 are stable.
- **Parquet feature caches** at `results/features/features_<lang>_<L>.parquet`.
  Re-running the classifier with different hyperparameters is now instant.
  Cache invalidates automatically on sample-count mismatch.
- **Single `StyloMetrix` instance per language**, reused across all
  lengths — loading the transformer model is the expensive step.
- **NaN handling**: `_clean_feature_matrix` coerces features to numeric,
  drops rows with any NaN and replaces remaining non-finite with 0.0.
  In practice we lost 1 row at L=2500 (EN) — harmless.
- **`cv_accuracy` auto-degrades folds**: if the smallest class has fewer
  than 5 samples, it uses `min(count)` folds instead. Kicks in only for
  exceptionally short corpora; not triggered in the final run.
- **HITL security hardening** on `download_corpus.py`:
  https-only, allow-listed hosts, 20 MB response cap, 30 s timeout,
  UTF-8-safe decoding with `errors="replace"`. Boundary validation of all
  network inputs is the relevant security requirement.

---

## 7. Reproduce-from-scratch checklist

```bash
cd text_length_2
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps stylo-metrix==0.1.9.1
python -m spacy download en_core_web_trf
python -m spacy download uk_core_news_trf

python download_corpus.py                 # idempotent; ~15–25 min first time
MPLBACKEND=Agg python experiment.py       # ~50 min cold, seconds if cached
MPLBACKEND=Agg python plot.py             # writes results/accuracy_vs_length.png
```

Deliverables produced in `results/`:

- `all_results.csv`, `english.csv`, `ukrainian.csv` (columns:
  `language, length, fold, accuracy`)
- `features/features_<lang>_<L>.parquet` (caches)
- `accuracy_vs_length.png` (comparison figure)

---

## 8. Ideas if this ever needs to be strengthened

- **Matched design**: pick 5 EN and 5 UK authors from the _same_ era and
  genre (e.g. 19th-c. realist novels only), re-run the same pipeline, and
  expect the two curves to essentially overlap. That would let us claim
  something stronger about the language itself.
- **Multiple random author draws**: instead of one fixed 5-author set per
  language, sample several 5-author tuples from a larger pool (say, 15
  candidates per language) and average — removes the specific-author
  luck-of-the-draw.
- **Paired per-length test**: a Wilcoxon signed-rank across folds at each L
  to report EN-vs-UK significance properly.
- **Feature-importance analysis**: StyloMetrix vectors are interpretable,
  so the RF `feature_importances_` can be decomposed to show _which_
  stylometric markers contribute most at each L — a nice interpretability
  story for the dissertation.
- **Alternative classifiers**: logistic regression with L2, or a linear
  SVM. They often slightly beat RF on normalized interpretable features
  and would strengthen the "stylometric pipeline" story by showing the
  result is not RF-specific.
- **Chunk sampling robustness**: currently chunks are drawn by a seeded
  shuffle + sort. For a more solid error bar, draw N=10 different
  40-chunk subsets per (author, L) and treat each as an independent CV
  run; the resulting std would reflect both CV noise and sample-choice
  noise.

---

## 9. Update 2025-04-25/26 — new length grid, cross-book mode, more UK data

**Length grid** (19 points): 100, 150, 200, …, 500 (step 50); 600–1000
(step 100); 1000, 1250, 1500 (step 250); 1500, 2000, 2500, 3000
(step 500 from 1500). Deduped on shared endpoints.

**`within_book`** (default) — `StratifiedKFold(5)` on _chunks_; same
semantics as before, but each chunk is now tied to the **source
file** (`book` = stem of `*.txt`); the split ignores `book` so
paragraph-level _topic_ of the same work can still leak. Use for an
**upper** bound in the dissertation when you allow within-corpus
variation.

**`cross_book`** — for round `r ∈ 0..R-1` with
`R = min_a (# per-author .txt on disk, represented in the sample after
L-word chunking)`,
hold out the _r_‑th _observed_ book of each author (by sorted book id from
data), test on the union of those 5 book-specific chunk sets, train on
all other books (all authors). Output: `all_results_cross_book.csv`,
`round` = `r`, _no_ 5 "fold" rows. Std is `std` across **rounds** (R is
≈3–5, so the band is wide). This is a **harsher** and more
dissertation-appropriate _“new work by a known author”_ estimate
than `within_book`.

**Chunk capping** — for each author with `B` book files, take at most
`ceil(40 / B)` random _non-overlapping_ L-word windows \_per*e at most
`ceil(40 / B)` random \_non-overlapping* L-word windows _per_ file, then
if the pool exceeds 40, downsample. Guarantees (when text allows) at
least one book worth of data per file for cross evaluation.

**Extra Ukrainian sources** in `books.py` (Nechui: `Кайдашева сім'я`,
`Дві московки`, `Запорожці (Нечуй-Левицький, 1940)`; Lesia: `В катакомбах
(1918)`) to raise the minimum #books and corpus volume. Re-run
`python download_corpus.py` to fetch; Wikisource titles are exact.

**Parquet** cache name includes the mode: `features_<lang>_<L>_<mode>.parquet`
— delete old `features_*` without the suffix if re-running a half-finished
job.

## 10. Update 2026-10-29 — cache keyed by text hash and extractor version

The per-`(lang, L, mode)` files above are replaced by one store per language
and extractor version: `results/features/<lang>/stylometrix-<version_id>/`
with `vectors.parquet` (index = SHA-256 of the chunk text), `extractor.json`
and `schema.json`. Reasons:

- The `within_book` and `cross_book` files held identical vectors; sampling
  does not depend on the mode, only the split does.
- The old cache was invalidated only by a row-count mismatch, so a new spaCy
  model or a custom StyloMetrix metric would silently reuse stale vectors.
  `version_id` hashes the package versions, the spaCy model and the metric list.
- Custom metrics must be defined before `stylometrix_spec()` is called, so
  they enter the registry and the version id.

A one-off script (since removed) imported the 38 + 38 mode-suffixed files
(3800 EN, 3475 UK vectors). A full rerun from the new store reproduces
`english*.csv` and `ukrainian*.csv` exactly without loading spaCy. All 94
legacy `features_*.parquet` files were then deleted, including the 9 + 9
without a suffix from the older corpus behind the §2 table. Those had no
`book` column and could not be mapped back to texts.

## 11. Update 2026-10-29 — corpus manifest and two corpus problems

`corpus_manifest.json` is rebuilt by `download_corpus.py` (offline with
`--manifest-only`); see the README. `corpus_version` = `73fc221d27c8c09a` for
the corpus behind the current results. The 44 existing files have
`provenance: null` because they predate the manifest; new downloads record
Wikisource revision ids and Gutenberg header dates automatically.
`--verify-sources` re-walks every Wikisource page tree at 0.8 s per request
(well over 20 min for UK), so run it once before freezing the corpus rather
than routinely. Gutenberg texts do get updated (Pride and Prejudice: "Most
recently updated: September 1, 2026", after our April download), which is why
the texts themselves are kept in git.

Problems found while curating metadata (recorded as `notes` in `books.py`):

- `ukrainka/talant.txt` (11.6k of Ukrainka's ~43k words) opened with
  "С. ВАСИЛЬЧЕНКО ТАЛАНТ ПОВІСТЬ": it is by Stepan Vasylchenko, not Lesia
  Ukrainka. All results up to `corpus_version` `73fc221d27c8c09a` include it
  under the wrong label. Removed and replaced by the only other genuine
  Ukrainka prose on uk.wikisource (`Така її доля`, `Чашка`, ~1k words each;
  her major dramas such as Кассандра or Камінний господар are not there).
  Ukrainka is now 6 files / ~34k words; `corpus_version` `ce892d16d6669b10`.
- The three Vynnychenko volumes overlap: `vybrani_tvory_1927` shares stories
  with `tvory_1930_1` (~9-12% of 8-word sequences) and `tvory_1929_3`
  (~3-6%). In `cross_book` rounds this text can be in both train and test.
  To be handled in `cross_book` splitting (drop test chunks overlapping
  training text), not by editing the files.

## 12. Update 2026-10-29 — saved splits and overlap exclusion

Train/test assignments are saved in `results/splits/<lang>/<mode>_<L>.json`
(see the README) and reused while `corpus_version`, the split parameters and
the sampled chunks are unchanged. English results are bit-for-bit identical
to the previous implementation in both modes.

Overlap check for `cross_book` test chunks: share of word 8-grams also found
in the author's other books, ignoring 8-grams that occur in books of two or
more authors. Without that filter an Austen table of contents ("chapter i
chapter ii …") counted as a reprint (0.10). With it, the largest English
value is 0.018; Ukrainian reprints reach 0.78. Threshold 0.10 excludes 143 of
2712 UK `cross_book` test chunks over all lengths, all Vynnychenko; none in
English.

Effect on UK `cross_book` (same corpus, exclusion on vs. off): the leak raised
accuracy by 0.006 on average, at most 0.025 (L=1000). The larger change from
the previous results comes from the Ukrainka fix (§11): UK `within_book`
gained up to 0.095 (L=100), with no exclusions involved.

Side finding: Gutenberg texts keep their tables of contents, so some chunks
are lists of chapter titles rather than prose. To be handled with text
normalization.

## 13. Update 2026-10-29 — feature selection on cached vectors

`--features` / `--exclude-features` (StyloMetrix group names or feature codes)
with `--tag` select columns of the cached vectors before classification and
write to `results/feature_sets/<tag>/`. Selection happens after the cache, so
ablations cost seconds. Selecting all five UK groups reproduces `ukrainian*.csv`
exactly. Smoke test at L=1000: excluding `PartOfSpeech` (93 of 105 features)
gave within 0.839 vs. 0.833 and cross 0.738 vs. 0.705, consistent with the
earlier observation that POS features are redundant here (one length only;
not a result yet). Options are CLI flags for now; they move into the YAML
experiment config in a later step.

## 14. Update 2026-10-30 — group-level feature importance (`feature_importance.py`)

Single-feature permutation importance was at most 0.008 because correlated
features cover for each other, so importance is now measured per StyloMetrix
group, on the `cross_book` rounds (books unseen in training), for all 19
lengths. It reuses the cache, the saved splits and the same Random Forest; the
full-model accuracies equal `*_cross_book.csv`. `experiment.py` gained
`split_masks` (shared train/test masks), and `feature_matrix` / `make_classifier`
are now public; `within_book` and `cross_book` results reproduce exactly.
Full run: about 19 min (EN about 40 s per length, UK about 20 s).

Means over the 19 lengths (cross_book; full model EN 0.699, UK 0.642):

| UK group     | shuffle drop | only group | without group |
| ------------ | -----------: | ---------: | ------------: |
| Lexical      |        0.143 |      0.569 |         0.640 |
| Grammar      |        0.121 |      0.579 |         0.581 |
| PartOfSpeech |        0.045 |      0.489 |         0.642 |
| Syntactic    |        0.024 |      0.454 |         0.629 |
| READABILITY  |        0.011 |      0.378 |         0.637 |

- UK: the model relies on Lexical and Grammar. Grammar is the only group whose
  removal clearly hurts (0.581 vs. 0.642); without Lexical the retrained model
  recovers (0.640), so its information is largely duplicated by the other
  groups. PartOfSpeech, Syntactic and READABILITY are redundant.
- EN: Lexical dominates (drop 0.174, alone 0.641, without 0.646), then
  Pronouns (0.067) and Syntactic (0.030); the other five groups are near 0.01.
  At L=3000, Lexical alone (0.903) matches all features (0.909).
- Add-features curves: about 40 top-ranked features reach full accuracy at
  L >= 500 in both languages; more features do not help.
- Impurity rankings disagree with group shuffling: UK `FKGL` is the
  second-ranked feature, yet shuffling READABILITY costs about 0. Impurity
  favours continuous features that duplicate others, so use it only to order
  the curve, not as an importance result.
- Caveat: 3 rounds (UK) / 4 (EN) of about 40–50 test chunks each, one
  classifier seed. Differences below about 0.05 are within noise until the
  `stats-tests` step adds intervals.

## 15. Update 2026-10-30 — run records

`run_record.py` writes a JSON record next to every results CSV
(`run_<mode>.json` from `experiment.py`, `run_<lang>.json` from
`feature_importance.py`): git commit and uncommitted changes (hash of
`git diff HEAD`, hashes of untracked `.py` files), corpus version, extractor
versions, every installed package, Python and OS, seed, classifier and split
parameters, and per-length NaN counts. Git is called without a shell, with
fixed arguments and a timeout; paths are stored relative to the project so the
record holds no user or host names.

NaN check of the current caches: 0 of 3,688 UK and 0 of 3,800 EN vectors have
a NaN, so no samples were dropped in any reported result. The record now makes
that visible per run instead of only as a log warning. `run_language` now
returns `(rows, nan_reports)`.

The committed results predate records; rerun `experiment.py --mode both`
(cache only, a few minutes) and `feature_importance.py` (about 19 min) after
committing to get records that point at a clean commit.

## 16. Update 2026-10-30 — statistical evaluation (`stats.py`)

`experiment.py` now also saves the predicted author of every test chunk
(`predictions*.csv`) and a `macro_f1` column; `cv_accuracy` and
`cross_book_accuracy` became one `evaluate`. Accuracies of the rerun equal the
committed CSVs exactly (190 within, 133 cross rows). `stats.py` computes
everything from the predictions in seconds. Pooled accuracy (all test chunks
of a length together) differs slightly from the mean over rounds in the score
CSVs and `plot.py` (UK cross L=1000: 0.711 vs. 0.705).

Implementation checks: own accuracy / macro-F1 code equals scikit-learn on
every group; Nemenyi uses `scipy.stats.studentized_range` instead of
`scikit-posthocs` (avoids its `statsmodels` / `seaborn` dependencies), and its
q values equal Demsar's (2006) table (k = 5: 2.728). Bootstrap resamples books
within each author, 2,000 times.

Results (cross_book unless noted):

- Intervals are wide: UK L=1000 0.711 [0.614, 0.806], EN 0.784
  [0.705, 0.852]; about ±0.1 with 15 (UK) / 20 (EN) held-out books.
- Plateau (no length from here on significantly below 3000 words): UK cross
  800, EN cross 2500, UK within 1250. EN within only at 3000, because 2500
  (0.920) is significantly below 3000 (0.965) while 1500 and 2000 are not.
- English vs. Ukrainian: in cross_book EN is higher at 16 of 19 lengths,
  mean +0.058, Wilcoxon over lengths p = 0.0002, but no single length is
  significant after Holm. Macro-F1: +0.095, 4 lengths significant,
  p < 0.0001. Within_book: UK higher on average (−0.026), p = 0.08, not
  significant.
- Macro-F1 exposed a failing author: Lesia Ukrainka's cross_book recall is
  0.46 (100–450 words), 0.36 (500–1000) and 0.11 (1250–3000; 6 of 56); UK
  cross macro-F1 0.651 vs. accuracy 0.796 at 3000 words. Two causes:
  - Genre: 79% of her 34,003 words are verse drama (`lisova_pisnya`,
    `boyarynya`, `v_katakombakh`); every other UK author is prose. Her one
    longer prose text, `koni_ne_vynni`, is recognized in 0–4% of chunks when
    held out, and in only 9% even in within_book (her other books: 80–93%).
    The class "Ukrainka" is learned largely as "drama".
  - Too little text: 34k words vs. 70k–206k for the others. At 3000 words she
    has 8 chunks (Kotsyubynsky 18, Nechui 27, Franko and Vynnychenko 40). Her
    short texts have no chunks from 1250 words, so round 2 then holds out
    `lisova_pisnya`, half of her text, and leaves her 3 training chunks at
    3000 words.
  - She is also over-predicted: of 220 UK cross chunks predicted as Ukrainka,
    119 belong to other authors (precision 0.46).
- `compare` all features vs. without PartOfSpeech (UK): mean −0.0005,
  Wilcoxon p = 0.59, 0 of 19 lengths significant (McNemar, Holm). The +0.033
  at L=1000 from §13 was noise.
- `friedman` all features vs. each group alone (UK, 57 blocks): p = 1.7e-37,
  CD = 1.00. Mean ranks: all 1.39, Grammar 2.54, Lexical 2.92, PartOfSpeech
  4.15, Syntactic 4.55, READABILITY 5.44. All features beat every single
  group; Grammar and Lexical are tied (p = 0.89), as are PartOfSpeech and
  Syntactic, and Syntactic and READABILITY.

The feature sets behind these tests are in `results/feature_sets/`
(`uk_no_pos`, `uk_only_<group>`; UK cross_book only).

## 17. Update 2026-10-30 — baselines (`baselines.py`)

Four methods on the same chunks and saved splits as the Random Forest
(`evaluate` now takes a model factory and optional text inputs; RF
predictions reproduce exactly). Fixed settings, nothing tuned:
logistic regression and histogram gradient boosting on StyloMetrix
features; character 2–4-gram TF-IDF + linear SVM and Burrows' Delta (300
most frequent words) on the chunk text. Full run about 10 minutes.
Output in `results/baselines/`, tests in
`results/stats/friedman_methods_<mode>[_<lang>]*`.

Mean accuracy over the 19 lengths (cross_book):

| Method   | EN    | UK    | UK at 3000 |
| -------- | ----- | ----- | ---------- |
| char_svm | 0.839 | 0.856 | 0.905      |
| logreg   | 0.729 | 0.722 | 0.895      |
| delta    | 0.689 | 0.742 | 0.973      |
| rf       | 0.699 | 0.642 | 0.798      |
| hgb      | 0.682 | 0.622 | 0.737      |

- Friedman over (language, length, round) blocks, cross_book: p = 1e-55,
  CD = 0.53. Mean ranks: char_svm 1.21, logreg 2.88, delta 3.16, rf 3.73,
  hgb 4.02. char_svm beats every other method, also per language and in
  within_book (rank 1.20). Logistic regression beats RF (Nemenyi p = 0.0001;
  UK alone p = 0.0002, EN alone p = 0.23). RF and gradient boosting are tied.
- So Random Forest is not the best classifier for StyloMetrix features: a
  linear model on the same features is 0.03 (EN) to 0.08 (UK) higher on
  unseen books. And on our corpus StyloMetrix features are well below plain
  character n-grams, especially for short texts (UK cross at 100 words:
  0.66 vs. 0.44).
- The EN > UK result of §16 depends on the method. In cross_book EN − UK is
  +0.058 for RF (p = 0.0001) and +0.060 for gradient boosting, but +0.007
  for logistic regression (p = 0.49), −0.017 for char_svm (p = 0.17) and
  −0.053 for Delta (UK higher, p = 0.006). It is a property of the
  tree models on StyloMetrix features, not of the languages.
- Caveat for char_svm: case and punctuation are kept, and the sources differ
  in typography per author (quotes: Nechui „“, Vynnychenko and
  Kotsyubynsky «», Ukrainka also ASCII "; en dashes only in Ukrainka;
  ASCII apostrophes in Twain only among EN). Character n-grams can learn
  these editorial marks, and names that recur across books (Holmes in 4 of
  5 Doyle books; Tom and Huck in two Twain books). Its lead might be
  partly inflated; §18 tests this (it is not: −0.004 after
  normalization). StyloMetrix
  counts punctuation by type (`L_PUNCT_DASH`, `SY_QUOTATIONS`), not by
  glyph, so it sees less of the typography.
- Ukrainka is the weakest UK author for every method (cross recall: rf
  0.36, hgb 0.38, delta 0.37, logreg 0.45, char_svm 0.46; others 0.61–0.91),
  so §16's genre explanation is not specific to StyloMetrix.

## 18. Update 2026-10-30 — text normalization (`textnorm.py`, `--normalize`)

Rules (`textnorm.py`, version 1; counts in `results/normalization/changes.csv`):

- Removed blocks:
  - Wikisource footnotes (`↑ …`) and `——————` separators: Franko 19.3 tokens
    per 1000 (3,370 tokens in `perekhresni_stezhky`), Vynnychenko and
    Kotsyubynsky 2.8, Nechui 0.3.
  - Gutenberg `[Illustration…]` / `[Copyright…]` blocks: Austen 1.4 per 1000.
  - Footnote bodies (`[1] …`, `[*Footnote…]`): Wells 0.6, Twain 0.2.
  - Author footnotes are removed too, as apparatus.
- Removed inside tokens: `_italics_` underscores (Austen 6.9, Twain 5.9 per
  1000), `*` markers, footnote references (`[1]`, `{1}`), and stress marks
  (Franko 0.3).
- Mapped to one form: apostrophes (`’` → `'`; Dickens 32 per 1000), double
  quotes (`“”«»„` → `"`), dashes (`–` → `—`; Ukrainka 1.6) and `…` → `...`
  (Vynnychenko 26, Kotsyubynsky 18).
- Spelling is not touched (Franko's Galician orthography stays).

Design: windows are counted on the raw tokens, only their text is
normalized. So the normalized run uses the same passages and saved splits,
predictions keep the raw chunk hash, and `stats.py compare` pairs raw and
normalized chunk by chunk. The feature cache needed no change: it is keyed by
text hash, so normalized vectors are cached next to the raw ones (no
normalization version in the extractor key needed).

- 95% of EN and 82% of UK chunks changed.
- 36 Franko and 5 Vynnychenko windows (over all lengths) keep under 90% of
  their tokens, because they were mostly footnotes. The worst, a 150-word
  window, keeps 11 words.
- 0 rows dropped for NaN, so the test sets are identical.
- Re-extraction took 78 minutes for both languages.
- Outputs: `results/normalized/` (Random Forest),
  `results/normalized/baselines/`,
  `results/stats/compare_<method>_raw_<within|cross>_vs_<method>_norm_<within|cross>*`,
  `friedman_methods_norm_<mode>*`.

Raw vs. normalized (mean accuracy difference over 19 lengths, normalized − raw):

| Method   | EN cross  | UK cross  | EN within | UK within |
| -------- | --------- | --------- | --------- | --------- |
| rf       | +0.003    | −0.005    | −0.002    | −0.012 \* |
| logreg   | +0.002    | −0.008 \* | −0.001    | −0.009    |
| hgb      | −0.007    | +0.004    | −0.005    | −0.013 \* |
| char_svm | −0.004 \* | −0.005    | −0.004 \* | +0.001    |
| delta    | +0.002    | +0.001    | −0.000    | +0.002    |

`*` Wilcoxon over lengths p < 0.05. No single length is significant for
any method (McNemar, Holm; smallest p = 0.22).

- Normalization changes nothing that matters. All differences are under
  0.015. The small consistent losses (UK within for the tree models, EN for
  char_svm) say the removed marks carried a little author signal, not that
  results were driven by them.
- char_svm keeps its lead: cross 0.835 EN / 0.851 UK (raw 0.839 / 0.856).
  Friedman over methods, normalized, cross_book: p = 1.6e-55. Ranks:
  char_svm 1.24, logreg 2.85, delta 3.16, rf 3.72, hgb 4.04, almost the same
  as raw. So the §17 typography caveat is refuted: character n-grams win on
  the text itself, not on the sources' typography. Recurring names remain a
  possible factor (not tested).
- Logistic regression still beats RF (Nemenyi p = 0.0001 cross, 0.0015
  within).
- EN − UK in cross_book is still method-dependent:
  - rf +0.065 (p < 0.0001) and hgb +0.049 (p = 0.003);
  - logreg +0.017 (p = 0.16), char_svm −0.016 (p = 0.21);
  - delta −0.051 (p = 0.006).
- Ukrainka is still the weakest author for every method (cross recall
  0.32–0.45; others 0.63–0.92). Franko's RF recall is unchanged (0.630 →
  0.639), so his footnote glossaries were not what identified him.

## 19. Update 2026-10-30 — faster StyloMetrix extraction (`--workers`, `--device`)

Re-extracting everything for the normalized texts took about 25 minutes per
language. Profiling 20 Ukrainian 1000-word chunks on one CPU process: 14.4 s
in total, of which spaCy parsing took 13.2 s (the transformer alone 8.9 s)
and the StyloMetrix metrics 1.9 s. So the parse is what has to get faster.

- Batching texts through `nlp.pipe` does not help on the CPU, and on the GPU
  it is slower (12.8 s at batch 8 against 10.4 s one at a time).
- spaCy on the Apple GPU (MPS) gives the same features as the CPU (max
  difference 0.0) and is about 1.4× faster.
- Several processes on one GPU use it better: two GPU processes handle
  2.6× as many chunks per second as one CPU process, two CPU processes 1.6×.

`experiment.py` now collects the chunks of every length first, extracts the
missing ones in batches of 16 across `--workers` processes (default 2) on
`--device` (default `auto`: GPU when available), and saves the store about
once a minute. Measured on 160 Ukrainian 1000-word normalized chunks
(times include loading the model):

| Setting            | Time    | vs. before |
|--------------------|---------|------------|
| 1 process, CPU (before) | 123.8 s | 1.0×  |
| 2 processes, CPU   | 85.0 s  | 1.5×       |
| 1 process, GPU     | 87.6 s  | 1.4×       |
| 2 processes, GPU (default) | 61.0 s | 2.0× |
| 3 processes, GPU   | 55.7 s  | 2.2×       |

Every setting gave vectors identical to the existing cache (max difference
0.0), so no results change. A CPU worker peaks at about 3 GB of memory.
The next step, parsing each book once and computing StyloMetrix on slices of
the parse, is a separate plan item: it changes the extractor, so it needs a
full re-extraction and a rerun of all results.

## 20. Update 2026-10-31 — parse each book once (`--parse book`)

Sections 13–19 were written with every chunk parsed on its own (commit
`c044c99`, now `--parse chunk`). Everything in `results/` has been
regenerated with `--parse book`, the new default:

- the Random Forest;
- logistic regression and gradient boosting, raw and normalized;
- the `uk_only_*` and `uk_no_pos` feature sets;
- `feature_importance.py`;
- every `stats.py` output.

char_svm and Delta do not use StyloMetrix, so their results are unchanged.

How it works (details in the README, "Parsing"):

- **Segments.** Each book is cut into segments of about 500 words, ending at
  a sentence end. Only the segments some chunk touches are parsed.
- **Parse cache.** Every segment parse is cached in `results/parses/`
  (spaCy `DocBin`, 128 MB for raw and normalized, both languages).
- **Chunks.** Each chunk is cut out of the parse with `Span.as_doc`, and only
  the StyloMetrix pipe runs on it.
- **Separate stores.** A vector now depends on the text around the chunk, so
  raw and normalized texts get separate stores (`normalization` is part of
  the extractor key).
- **Unchanged.** Old per-chunk vectors stay valid under `--parse chunk` (same
  `version_id`).

### Speed

Words parsed, over all 19 lengths:

| Language | Per chunk | Per book segment |
| -------- | --------: | ---------------: |
| English  |     3.39M |            1.98M |
| Ukrainian|     2.69M |            0.67M |

Same chunks for both modes: every length, first book of each author, two GPU
workers, fresh caches.

| Language  | Chunks | `--parse chunk` | `--parse book` | Speed-up |
| --------- | -----: | --------------: | -------------: | -------: |
| Ukrainian |    927 |           282 s |           80 s |     3.5× |
| English   |    836 |           300 s |          268 s |     1.1× |
| English, 4 workers | 836 | | 189 s | 1.6× |

English gains little because its StyloMetrix metrics are expensive:

- 196 metrics against 105 for Ukrainian;
- on the CPU they take 42% of the per-chunk time in English, against 9% in
  Ukrainian;
- they run once per chunk in both parse modes, and they run on the CPU, so
  more workers help there (`--workers 4`).

Full re-extraction with the defaults:

| Text       | English | Ukrainian |
| ---------- | ------: | --------: |
| Raw        |  17 min |     5 min |
| Normalized |  17 min |   4.5 min |

The whole rerun (extraction, Random Forest and the two feature-based
baselines, raw and normalized) took 58 minutes. Before, extraction alone took
about 25 minutes per language on one CPU process. The parse cache also makes
later runs with new lengths or new metrics skip parsing.

### Are the vectors the same?

No, and they cannot be. A transformer tags a token slightly differently
depending on where the parsed text starts. Parsing a 1000-word chunk alone,
and again with the 50 words before it, changes these shares of tokens in the
middle 60% of the chunk (10 Nechui chunks):

| Attribute       | Share changed |
| --------------- | ------------: |
| POS tag         |          0.7% |
| Morphology      |          1.3% |
| Dependency label|          1.6% |
| Head            |          2.2% |

So the per-chunk parse is not a reference either: its context just starts at
an arbitrary window boundary.

Checks:

- **Slicing and caching are lossless.** A chunk that is exactly one segment
  gets the per-chunk vector exactly (max difference 0.0). The text of every
  sample (14,330, raw and normalized, both languages) is reproduced exactly
  from the book's word range.
- **Vectors, book against chunk parse.** 186 UK chunks, first book per
  author, L = 100, 300, 1000, 3000. Per-feature correlation has a median of
  0.994–0.998 (lowest 0.36, at L = 100), and the mean absolute difference is
  about 3% of a feature's standard deviation at every length. Most changed:
  `POS_OTHER` 0.29 sd, `SY_ELLIPSES` 0.21, `SY_PARATAXIS` 0.17. The
  difference does not shrink with length, so it is the context effect above,
  not the chunk edges.

### Are the results the same?

Book minus chunk parse, raw text. "Same prediction" is the share of test
chunks whose predicted author did not change.

| Method | Mode   | EN acc. diff | UK acc. diff | Same prediction |
| ------ | ------ | -----------: | -----------: | --------------: |
| rf     | within |      −0.0003 |      −0.0014 |           91.9% |
| rf     | cross  |      +0.0015 |      −0.0012 |           89.2% |
| logreg | within |      −0.0008 |      +0.0004 |           95.7% |
| logreg | cross  |      −0.0024 |      −0.0047 |           95.1% |
| hgb    | within |      −0.0008 |      +0.0007 |           88.6% |
| hgb    | cross  |      −0.0066 |      +0.0130 |           85.8% |

- **Significance.** No Wilcoxon over lengths is significant (smallest
  p = 0.09, hgb UK cross). No single length is significant either (McNemar,
  Holm; smallest p = 0.22).
- **Normalized texts.** All differences are within ±0.006, with no
  significant Wilcoxon. One single length is significant: hgb, EN within,
  800 words, normalized (0.835 → 0.755, Holm p = 0.029). That is one of
  456 per-length tests, with Holm applied per comparison only, from the
  least stable model. I treat it as chance.
- **Seed reference.** The Random Forest with seed 43 instead of 42, on the
  same vectors, gives the same prediction for 88.5–92.8% of test chunks, and
  mean accuracy changes of up to 0.009. Changing the parse moves the results
  about as much as changing the classifier seed.

### What changed in the earlier conclusions

All main conclusions hold:

- char_svm ranks first;
- logistic regression beats the Random Forest (Nemenyi p = 0.0014 cross,
  0.0083 within);
- the Random Forest and gradient boosting are tied;
- EN > UK on unseen books holds for the tree models only;
- Ukrainka is the weakest author (RF cross recall 0.36);
- Lexical and Grammar are the most important UK groups, and all features
  beat every single group;
- normalization changes nothing that matters.

Numbers that moved:

- **Plateau (§16).** This is the shortest length from which no length is
  significantly below 3000 words:

  | Mode, language | Chunk parse | Book parse |
  | -------------- | ----------: | ---------: |
  | EN cross       |        2500 |       1000 |
  | UK cross       |         800 |        900 |
  | EN within      |        3000 |       1250 |
  | UK within      |        1250 |       1250 |

  The curves barely moved. The rule is decided by single lengths whose
  interval bound is near zero. Under the chunk parse, the gap to 3000 words
  had a lower bound of +0.006 at EN cross 2000 and +0.005 at EN within 2500;
  now these are −0.000 and −0.020. So the plateau is not a stable number at
  this sample size. Report it as a range (EN and UK cross: from about
  1000 words; within: about 1250), or use a rule that needs more than one
  length (a fitted saturation curve, or two lengths in a row).
- **EN − UK, within_book.** Accuracy −0.025, Wilcoxon p 0.080 → 0.045, so UK
  is now significantly higher. Macro-F1 stays not significant (p = 0.11).
  Cross_book is unchanged: +0.060, p = 0.0003.
- **EN − UK per method, cross_book (§17).** Mean accuracy difference, with
  the Wilcoxon p:

  | Method | Chunk parse      | Book parse      |
  | ------ | ---------------- | --------------- |
  | rf     | +0.058 (0.0002)  | +0.060 (0.0003) |
  | hgb    | +0.059 (0.003)   | +0.040 (0.03)   |
  | logreg | +0.006 (0.54)    | +0.008 (0.57)   |

- **Mean cross_book accuracy (§17 table).**

  | Method | EN    | UK    |
  | ------ | ----: | ----: |
  | rf     | 0.701 | 0.640 |
  | logreg | 0.727 | 0.718 |
  | hgb    | 0.676 | 0.635 |

  Friedman mean ranks: char_svm 1.22, logreg 3.00, delta 3.13, rf 3.74,
  hgb 3.91.
- **Nemenyi results that crossed 0.05.**
  - logreg vs. delta, within_book: p 0.038 → 0.24, no longer significant.
  - Syntactic vs. READABILITY, UK groups: p 0.12 → 0.027, now significant.
- **UK groups ranks.** all 1.50, Grammar 2.66, Lexical 2.82, PartOfSpeech
  4.07, Syntactic 4.44, READABILITY 5.51. Grammar and Lexical are still tied
  (p = 0.997).
- **Group importance (§14).** Same order in both languages; shuffle drops
  change by at most 0.005.
- **Without PartOfSpeech (UK).** −0.0035, p = 0.91, still nothing.
- **Normalized minus raw (§18 table)**, for the StyloMetrix methods. `*`
  marks Wilcoxon p < 0.05.

  | Method | EN cross | UK cross | EN within | UK within |
  | ------ | -------: | -------: | --------: | --------: |
  | rf     |   −0.004 |   −0.007 |    −0.001 | −0.007 \* |
  | logreg |   +0.008 |   −0.009 |    +0.000 |    −0.006 |
  | hgb    |   +0.005 |   −0.005 |    −0.007 | −0.014 \* |

  logreg UK cross loses its `*` (p = 0.068). The RF UK cross macro-F1 loss
  is no longer significant either (p 0.016 → 0.16).

## 21. Update 2026-10-31 — lockfile, tests, lint, vulnerability audit

**Lockfile.** `requirements.lock` pins all 88 runtime packages with hashes,
including StyloMetrix and both spaCy models (by URL and sha256), and is
installed with `pip install --no-deps --require-hashes`. A fresh
environment built from it loads both models. Dev tools are in
`requirements-dev.lock`, compiled against the runtime lock.

**Vulnerabilities.** `pip-audit` on the environment found High and Critical
advisories in pillow, transformers, urllib3, certifi, anyio, fsspec,
protobuf, pyarrow, soupsieve and filelock. Two changes removed all of them:

- `spacy[transformers]` was replaced by `spacy-curated-transformers`, which
  both models actually use. That removes spacy-transformers, transformers,
  tokenizers, huggingface-hub, safetensors, hf-xet, protobuf and pyyaml;
  nothing in the project or in StyloMetrix imports them. Both models parse
  normally without them. The Modern-LiBERTa plan item will need a current
  `transformers` again.
- anyio, certifi, filelock, fsspec, idna, pillow, pyarrow (16.1 → 23.0.1),
  soupsieve, urllib3, requests and pip were raised to their first fixed
  versions. spaCy, the models, StyloMetrix, torch, scikit-learn, numpy and
  pandas are unchanged, so the extractor version ids are unchanged.

Accepted (medium or low): scikit-learn 1.4.2 (fix in 1.5.0, which could change
the Random Forest results), setuptools 81 (torch 2.11 needs < 82), torch 2.11
(low).

Before and after the change, the same fingerprints were compared: all six
cached vector stores (read with the new pyarrow), a fresh parse and
StyloMetrix vector per language, and the within/cross accuracy and every
prediction at length 1000 in both languages. All identical. `stats.py`
summary, language tables and plots, recomputed from the committed predictions,
also match `results/stats/` exactly.

**Tests** (`pytest`, 76 fast tests, about 8 s; `pytest -m slow`, 16 more,
about 25 s). The fast tests use three synthetic authors in a temporary
folder and include a fixed-seed check of chunks, splits, per-fold accuracy and
predictions. The slow tests found nothing new:

- A chunk cut from a book parse gets exactly the vector of the chunk parsed
  alone (one-segment chunk, both languages, raw and normalized, with “”
  quotes).
- The cached vectors and saved splits reproduce the committed
  `all_results*.csv` scores exactly at lengths 100, 1000 and 3000.

One detail found by the tests: a chunk cut from inside a segment keeps the
trailing space of its last token (`Span.as_doc`), so its `doc.text` ends
with a space that a chunk parsed alone does not have. No English or
Ukrainian StyloMetrix metric is affected: they use `doc.text.split()`,
regexes that cannot match whitespace, or `len(doc.text) < 100`, which no
chunk of 100 or more words is near.

**Lint and types.** `ruff` (pyflakes, bugbear, bandit security rules,
pyupgrade) and `mypy` are configured in `pyproject.toml` and pass. Code
changes, none of which changes behaviour on valid inputs: `zip(...,
strict=True)` wherever two sequences must be equally long; `run_record.py`
runs git by its absolute path; `_book_jobs` raises a clear error for a
chunk-parse spec; type annotations; two equivalent rewrites in `stats.py`
(`np.add.at` on a column view, plain floats in `_boot_p`).

## 22. Update 2026-10-31 — YAML experiment configs (`config.py`, `configs/`)

Every committed result now has a config file, 11 in total:

- `experiment/main.yaml` and `experiment/normalized.yaml`;
- six Ukrainian feature sets: `uk_no_pos` and `uk_only_<group>`;
- `baselines/raw.yaml` and `baselines/normalized.yaml`;
- `feature_importance/cross_book.yaml`.

`experiment.py`, `baselines.py` and `feature_importance.py` take
`--config FILE`. The keys are the command-line options, so a config is just a
saved command line. Options on the command line override the file.

`config.py` defines one Pydantic model per script. The model holds the
defaults, so the scripts' argparse options no longer carry their own. It
checks the file and the merged command line alike:

- unknown keys (typos) and a config written for another script;
- lengths: 10 to 100,000 words, no repeats;
- modes, devices, parse units and baseline methods;
- workers: 1 to the number of CPUs;
- a feature selection without a `tag`;
- tags and feature names that are not plain names.

The default length grid and the tag pattern moved from `experiment.py` to
`config.py`. YAML is read with `safe_load` and limited to 64 KB. Each run
record now has a `config` section: the file (path, SHA-256) and the values
used. The MLflow plan item will log this section with each run.

Not configurable: the random seed, 40 chunks per author, 5 folds, the overlap
threshold and the classifier settings. Saved splits are stored per language,
mode and length only, so a config that changed the seed or the chunk cap would
overwrite the committed splits. Making them configurable would first need
split files keyed by these settings.

Checks:

- **Tests (34 new).** For each config, the arguments equal those parsed from
  the `argv` in the committed run record. Each invalid case listed above is
  rejected, unsafe YAML tags (`!!python/object/apply`) are refused, and
  command-line overrides work.
- **End to end.** I ran one config of each script at length 1000 into a
  scratch folder (feature set `uk_only_Grammar`, the logreg and delta
  baselines, Ukrainian cross-book importance). Scores and importances were
  identical to the committed CSVs.

New dependency: `pyyaml==6.0.3`, with no known vulnerabilities. It is added to
`requirements.txt` and the lock. `pydantic` was already installed for spaCy
and is now pinned directly.

## 23. Update 2026-10-31 — modular package (`authorship/`)

The code is now a package with one module per layer of the architecture. The
scripts in the project folder only parse the command line. The earlier
sections name the files of their time: what was in `experiment.py` is now in
`preprocessing/chunks.py`, `extractors/`, `cache.py`, `selection.py`,
`splits.py`, `models.py`, `evaluation.py` and `runs/experiment.py`.

Before, `experiment.py` had 1,251 lines, from chunking to the CLI.
`baselines.py`, `stats.py`, `feature_importance.py` and the tests used about
50 of its names, many private, through `import experiment as ex`.
`baselines.py` had its own method table.

What changed besides moving code:

- **The `Extractor` interface** (`extractors/base.py`). An extractor has a
  spec (id, version, schema), turns the chunks missing from the cache into
  jobs, and names a worker initializer. `cache.fill` runs the jobs in this
  process or in worker processes, saves every minute and resumes. Before,
  this loop was written for StyloMetrix only. The parse-once settings
  (`parse`, `parse_dir`) moved from the generic spec to `StyloMetrixSpec`.
  The neural extractor of `neural-fusion` only needs a spec and jobs.
- **One model registry** (`models.METHODS`): the Random Forest and the four
  baselines, each with its input (features or text) and plot label.
  `baselines.py` runs `models.BASELINES`.
- **One loader per length** (`runs/common.py`): chunks, cached features and
  the saved split. The three scripts each repeated it before.
- **Paths read at call time** (`paths.py`). Tests redirect every cache with
  one fixture.
- **Expected authors from `books.py`.** The two hard-coded author sets were
  equal to the keys of `ENGLISH` and `UKRAINIAN`.
- **Layer check** (`tests/test_architecture.py`). Every module imports only
  earlier layers, and none imports a script.
- **Renames:** `extract_features` is now `cache.cached_features`, because it
  only reads the cache, and `prefetch_features` is now `cache.fill`. Names
  used by other modules or tests lost their underscore.
- **Warning moved:** "author has fewer chunks than folds" is now logged by
  the within_book split instead of by chunking.

Checks:

- **Same outputs.** I ran the old code (`HEAD` in a git worktree) and the new
  code on the same 15 commands: every script, all modes and methods, the
  normalized runs, the three `stats.py` commands, `plot.py`,
  `textnorm.py`, `download_corpus.py --manifest-only` and
  `--list-features`. All 275 output files are byte-identical. That covers the
  CSVs, predictions, figures, splits and the manifest. Run records are equal
  apart from timestamps and git state.
- **Worker processes.** Eight Ukrainian chunks extracted with two spawned
  workers into an empty cache got exactly the cached vectors.
- **Tests:** 156 fast tests pass. 46 of them are new: mostly the import
  check, which runs once per module and script, plus the extractor interface
  and every registered model. The 16 slow tests pass too.

## 24. Update 2026-10-31 — MLflow as the experiment manager (`tracking.py`, `track.py`)

MLflow 3.17.2 with a local SQLite database (`results/mlflow/`, not in git)
is now the index of all runs. The files in `results/` stay the source of
truth, and MLflow never holds anything they don't:

- **One adapter** (`authorship/tracking.py`) turns a run record into an
  MLflow run. Every script already wrote its records through
  `run_record.write`, so each script got logging by changing one call to
  `tracking.save_record`. The record's own times become the run's start and
  end.
- **Accuracy by length is a step metric** (`uk/accuracy` at step 500,
  1000, …), so MLflow's chart of a run is the length curve, and selecting
  several runs overlays their curves. The Random Forest, the baselines, the
  feature sets and the normalized runs share the `classification`
  experiment for this reason.
- **Backfill and rebuild.** `python track.py sync` logged the 50 existing
  records (about 7 s) and skips records it has seen, by SHA-256. Deleting
  `results/mlflow/` and syncing again gives the same index.
- **Failures don't lose results.** If MLflow logging fails, the CSVs and the
  record are already written. The script warns and suggests `track.py sync`.
- **No model registry yet.** No script saves a model so far. It is its own
  to-do (`model-registry`), right before the attribution tool, its first
  user.

Dependency check: MLflow resolves against the lock without changing any
pinned package and adds 52 packages. `pip-audit` finds nothing new: the same
three accepted issues (scikit-learn 1.4.2, setuptools 81, torch 2.11), as
before. The dev lock is unchanged.

Security:

- MLflow 3 sends anonymous usage telemetry by default. `tracking.py` sets
  `MLFLOW_DISABLE_TELEMETRY`, `DO_NOT_TRACK` and
  `MLFLOW_DISABLE_AGENT_HINT` when it is imported, because MLflow reads them
  once, at its own import. A test checks that `tracking` is the only module
  that imports `mlflow`, and the slow test checks that MLflow's telemetry
  client is off.
- The first live check imported `mlflow.entities` before the variables were
  set, so that one run started MLflow with telemetry on. It ran in a sandbox
  that only allows package-index and git hosts, so the telemetry host was
  most likely unreachable. The import order is fixed and covered by the
  tests above.
- `track.py ui` binds to 127.0.0.1. MLflow stores the user as `unknown`, so
  the database holds no user names, though it does hold absolute paths to
  the artifacts, which is one reason it is not in git.
- Artifacts are only the files a record lists, inside the record's folder.

Checks: 170 fast tests (14 new) and 17 slow tests (1 new) pass; ruff and mypy
are clean. A live run of `experiment.py` logged its record with both lengths
as steps, and the same run with `--no-mlflow` logged nothing. The UI served
the runs and their curves through its REST API.

## 25. Update 2026-11-01 — late fusion of char n-grams and StyloMetrix (`fusion.py`)

The question a reviewer asks first: does StyloMetrix add anything beyond
character n-grams? The fusion methods fit the char SVM (on the text) and the
StyloMetrix logistic regression (on the features) on the same training
chunks and combine their class probabilities. Three strategies:

- `fusion_mean`: the average of both probability vectors;
- `fusion_weighted`: a weighted average, the weight chosen on a 0.1 grid by
  the log loss of out-of-fold probabilities;
- `fusion_stacking`: logistic regression on the out-of-fold probabilities.

Design:

- **No test data in any choice.** The weights and the stacker are learned
  from out-of-fold probabilities of the training chunks. Their inner folds
  mirror the outer split: in cross_book each inner fold holds out whole
  books of every author (round-robin over each author's books), so the
  weights are chosen on unseen books, as the test is. In within_book the
  inner folds are stratified by chunk, as the outer ones are. With
  `StratifiedGroupKFold` an author could be missing from a fold, so the book
  folds are built directly.
- **Probabilities for the SVM.** `LinearSVC` has none. `PlattSVM` wraps it
  in `CalibratedClassifierCV` (sigmoid, `ensemble=False`, so the final SVM is
  the one of `char_svm`, fit on all training chunks). The first full run
  failed at UK 1500 words, cross_book: inside an inner fold, Ukrainka had
  fewer than 3 training chunks for the 3 calibration folds. The folds now
  shrink to the smallest author's chunk count. With one chunk, the sigmoid
  is fit on the training chunks themselves (with a warning; this happened
  twice in the whole grid, both in inner folds). The grid was rerun from
  scratch.
- **Swappable.** A strategy is a class in `fusion.STRATEGIES`, and a block is
  a `(name, input, model)` entry in `models.FUSION_BLOCKS`. The neural
  embeddings of `neural-embeddings` become a third block without changing the
  fusion code.
- **Same runner.** The fusion methods are three more entries in
  `models.METHODS` with the input `blocks` (features and text together, with
  the book of each row), run by `baselines.py --config
  configs/baselines/fusion.yaml`. The default `baselines.py` run is
  unchanged (the four baselines; fusion takes about 45 minutes).

Results (mean accuracy over the 19 lengths; char_svm and logreg from §17):

| Method            | within EN | within UK | cross EN | cross UK |
| ----------------- | --------- | --------- | -------- | -------- |
| `char_svm`        | 0.941     | 0.970     | 0.839    | 0.856    |
| `logreg`          | 0.795     | 0.847     | 0.727    | 0.718    |
| `fusion_mean`     | 0.897     | 0.950     | 0.827    | 0.823    |
| `fusion_weighted` | 0.945     | 0.977     | 0.868    | 0.835    |
| `fusion_stacking` | 0.940     | 0.975     | 0.858    | 0.796    |

Against `char_svm` alone, cross_book (`stats.py compare`, B − A over
lengths, Wilcoxon):

| Fusion     | EN accuracy             | EN macro-F1             | UK accuracy             | UK macro-F1             |
| ---------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| `mean`     | −0.011 (p 0.41)         | −0.007 (p 0.74)         | −0.033 (p 0.008)        | −0.015 (p 0.10)         |
| `weighted` | **+0.029** (17 of 19 lengths higher, p 0.0002) | **+0.033** (18 of 19, p < 0.0001) | −0.021 (p 0.010) | −0.004 (p 0.47) |
| `stacking` | +0.019 (p 0.0006)       | +0.024 (p < 0.0001)     | −0.062 (p < 0.0001)     | −0.108 (p < 0.0001)     |

No single length is significant by McNemar after Holm for `weighted`
(the gain is spread thinly over all lengths), so the claim rests on the
consistency over lengths. In within_book, `weighted` is +0.004 (EN, p 0.04)
and +0.007 (UK, p 0.005) above `char_svm`. Friedman over all eight methods
(cross_book, 133 blocks, p ≈ 1e-127): mean ranks `fusion_weighted` 2.35,
`char_svm` 2.71, `fusion_stacking` 2.80, `fusion_mean` 3.04, then delta
5.70, logreg 5.84, rf 6.70, hgb 6.86; Nemenyi does not separate the top four
(critical difference 0.91).

What explains it (cross_book, chunks pooled over lengths):

- **English: StyloMetrix helps the author the n-grams miss.** Dickens'
  recall rises from 0.55 (char_svm) to 0.72 with every fusion; the others
  stay within 0.01–0.03. Logistic regression is right where the SVM is wrong
  on 6.7% of the chunks; the oracle (either one right) reaches 0.906, and
  `weighted` gets 0.868 of it.
- **Ukrainian: little to add.** Logistic regression is right where the SVM is
  wrong on only 3.9% of the chunks (oracle 0.893). Fusion moves errors
  around: Ukrainka up (0.46 to 0.56 with `weighted`), Franko down (0.89 to
  0.80), probably because the n-grams carry Franko's Galician spelling that
  StyloMetrix does not see. `stacking` drops Ukrainka to 0.14: with few
  Ukrainka chunks in the out-of-fold data, the stacker learns to avoid her,
  which is the macro-F1 loss above.
- **The learned weights** of the SVM average 0.99 in within_book (inner
  folds by chunk, where the n-grams are near-perfect), and 0.80 (EN) and
  0.83 (UK) in cross_book, ranging from 0.3 to 1.0 in English and from 0.0 to 1.0 in Ukrainian.

So StyloMetrix adds a small, consistent gain on unseen English books and
none in Ukrainian. Weighted averaging is the only strategy that never loses
much; plain averaging overweights the weaker block, and stacking overfits
the small out-of-fold sets. For `neural-embeddings` this sets the bar: a
new block helps only if it is right where the char SVM is wrong, and the
oracle shows the room StyloMetrix leaves above the char SVM (about 7 points
in English, 4 in Ukrainian).

Modifiability (for `se-quality`): fusion adds `authorship/fusion.py`
(180 lines), `configs/baselines/fusion.yaml` and `tests/test_fusion.py`.
Outside them, 10 files change by 172 lines added and 38 removed. Most of it
is `models.py` (the blocks, `PlattSVM`, three registry entries, record
settings for fusion), plus `evaluation.model_inputs` (the input of each
method), a second figure, the method choices of the config and the CLI, the
new layer in the layer test, and the tests. The splits, the cache,
`stats.py` and MLflow needed no change: the fusion predictions have the
format of every other method.

Outputs: `results/baselines/fusion_{mean,weighted,stacking}/`,
`results/baselines/accuracy_fusion.png`,
`results/stats/compare_char_svm_vs_fusion_*`,
`compare_char_svm_within_vs_fusion_weighted_within*` and
`friedman_methods_fusion_cross_book_*`. `accuracy_by_method.png` was redrawn
byte-identical.

Checks: 191 fast tests (21 new: strategies, book folds, the one-book and
one-chunk fallbacks, that within_book fusion gets no books, record settings,
the config) and 17 slow tests pass; ruff and mypy are clean.

---

## 26. Update 2026-12-22 — reference results recomputed in Docker (linux/amd64)

The Apple Silicon Mac that computed §9–§25 is gone, and the locked torch has
no wheel for the Intel Mac used now. The `Dockerfile` installs the same lock
on Linux with the CPU build of the same torch. The feature cache and every
committed result were recomputed there. **The numbers in §1–§25 are the Mac
numbers;** from here on the reference is this environment (ADR 0022).

- **Cost.** StyloMetrix extraction, both corpora, raw and normalized:
  4 h 50 min (raw 2 h 18 min, normalized 2 h 30 min) on an 8th-gen Core i7
  with 4 workers × 2 threads, 3.8 GB in the container. Without a thread
  cap each worker starts one thread per core and extraction is about 5×
  slower; 6 workers need more than 10.7 GB. Then baselines 13 min (raw) and
  13 min (normalized), the six UK feature sets 45 s each, importance
  1 h 40 min, fusion 1 h 30 min, statistics 2 min.
- **What is identical.** Splits and test chunks everywhere. The predictions
  of logreg, hgb, char_svm, Delta and the three fusion methods, raw and
  normalized, are byte-identical to the Mac ones.
- **What differs: only the Random Forest.** 0.2–0.7% of its predictions per file, 190 of 41,570 in all
  (`python tools/compare_runs.py 51d1e3d`):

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

- **Cause: the CPU architecture, in the Random Forest's training, not the
  feature extraction.** Nudging every feature by one unit in the last place
  changes 0 RF predictions (of 2,721), and the RF fitted on the Docker
  vectors with the same scikit-learn on emulated linux/arm64 gives the Mac
  predictions exactly (0 of 7,093 in the 40 cells that differ; amd64: 64). So
  the spaCy/StyloMetrix vectors are the same on macOS/arm64 (Apple GPU) and
  Linux/amd64 (CPU), as §19 found for CPU vs. GPU on the Mac; tree building
  resolves near-tied splits differently on arm64 and amd64.
- **What the Random Forest numbers become** (mean over the 19 lengths; all
  other methods unchanged):
  - RF accuracy: EN cross 0.701 → 0.699, UK normalized cross 0.634 → 0.635;
    EN within 0.788, UK within 0.813, UK cross 0.640 unchanged.
  - EN − UK (§16, §20): cross_book accuracy +0.060 (p 0.0003) → +0.059
    (p 0.0004), EN higher at 15 of 19 lengths (was 16); macro-F1 +0.096 →
    +0.094, Holm-significant lengths 3 → 4. Within_book accuracy −0.025,
    p 0.045 → 0.032, so UK stays significantly higher; macro-F1 p 0.11 → 0.10.
  - Without PartOfSpeech (§16): mean −0.0035 → −0.0026, Wilcoxon p 0.91 →
    0.95; at 350 words McNemar p = 0.049 uncorrected (Holm 0.83), so still
    no length is significant.
  - Methods, cross_book Friedman (§17): mean ranks char_svm 1.21, logreg 2.99,
    delta 3.12, rf 3.76, hgb 3.91, the same order; logreg beats RF, Nemenyi
    p 0.0014 → 0.0007 (UK alone 0.0009 → 0.0010).
  - UK groups (§16): ranks all 1.50, Grammar 2.68, Lexical 2.81,
    PartOfSpeech 4.09, Syntactic 4.42, READABILITY 5.51, the same order.
  - Group importance (§14): every UK and EN mean moves by at most 0.002.
  - The plateau lengths do not change.
  - Of 1,443 p-values in `results/stats/`, 3 cross 0.05, all single lengths
    near the threshold: the one above, EN − UK within 400 words (p 0.049 →
    0.09) and EN − UK cross macro-F1 at 2000 words (Holm 0.064 → 0.048).
- **So:** every method is reproduced across platforms; tree ensembles exactly
  only on the same CPU architecture. `pytest -m slow` passes on linux/amd64
  (Docker, CI runners); on Apple Silicon it fails for the Random Forest by
  design. No conclusion of §1–§25 changes.

---

## 27. Update 2026-12-23 — «Коні не винні» is by Kotsiubynskyi; Ukrainian results recomputed

- **The error.** `koni_ne_vynni` (5,131 words) was filed under Lesia Ukrainka.
  Mykhailo Kotsiubynskyi wrote it
  ([osvita.ua](https://osvita.ua/school/literature/k/70343/)). As
  with `talant` (§11), the Wikisource title, `Коні не винні (19??)`, names
  no author, which is probably how it was missed.
- **How it was found.** While checking the first hybrid results by book: when
  the text was held out, char_svm gave 87 of its 105 chunks to Kotsiubynskyi,
  the neural model 77 and StyloMetrix with logistic regression 89. §16
  had seen the low recall and explained it by genre.
- **The other texts.** The openings, titles and held-out predictions of the
  other 21 Ukrainian texts show no second case. This cannot be automated on
  the models' word alone: trained on every other text at 300 words, char_svm
  also gives 8 of 10 chunks of *David Copperfield* to Austen, and only 1 of 5
  of `koni_ne_vynni` to Kotsiubynskyi. The author has to come from a source.
- **The correction.** The file moved to `kotsyubynsky/`; `corpus_version`
  `ce892d16d6669b10` → `5d56e7ff3e7c055c`. Kotsiubynskyi has 7 texts and
  75,659 words, Lesia Ukrainka 5 texts and 28,872 words, of which 93% are
  verse drama. All splits were rebuilt: `lisova_pisnya` now takes the third
  cross_book round for Ukrainka, and the per-text cap of both authors
  changed, so 280 of the 3,318 Ukrainian chunks are new. All English CSVs are
  byte-identical.
- **Ukrainian results**, mean over the 19 lengths. The changes come from the
  label and from the new test text and chunks together:

| Method | within before | within now | cross before | cross now | cross macro-F1 before | cross macro-F1 now |
|---|---:|---:|---:|---:|---:|---:|
| Char 2–4-grams + SVM | 0.970 | 0.977 | 0.856 | 0.877 | 0.779 | 0.821 |
| Fusion, weighted (char SVM + StyloMetrix) | 0.977 | 0.984 | 0.835 | 0.863 | 0.777 | 0.822 |
| Fusion, mean | 0.950 | 0.958 | 0.823 | 0.850 | 0.770 | 0.816 |
| Fusion, stacking | 0.975 | 0.981 | 0.796 | 0.880 | 0.702 | 0.827 |
| Neural + logistic regression | 0.961 | 0.967 | 0.826 | 0.872 | 0.757 | 0.824 |
| Neural + Random Forest | 0.915 | 0.934 | 0.767 | 0.780 | 0.676 | 0.695 |
| StyloMetrix + logistic regression | 0.847 | 0.885 | 0.718 | 0.724 | 0.658 | 0.669 |
| Burrows' Delta | 0.835 | 0.856 | 0.742 | 0.757 | 0.660 | 0.698 |
| StyloMetrix + gradient boosting | 0.804 | 0.837 | 0.635 | 0.696 | 0.573 | 0.682 |
| StyloMetrix + Random Forest | 0.813 | 0.837 | 0.640 | 0.664 | 0.583 | 0.636 |

- **Conclusions that change:**
  - *Neural vs. char n-grams* (ADR 0025): the neural model is no longer behind
    on unseen books. −0.029 (p = 0.003) → −0.003 (p = 0.76), macro-F1 +0.009.
    Its lead over StyloMetrix with the same classifier grows from 0.109 to
    0.149 (higher at all 19 lengths, 14 significant on their own).
  - *Room for a hybrid:* the neural model is right on 176 of the 326
    cross_book chunks char_svm gets wrong (was 139 of 375), StyloMetrix on
    103. At least one of the three is right on 95.7% (was 92.2%).
  - *English vs. Ukrainian* (§16): the English lead on unseen books shrinks from
    0.059 to 0.037 (p = 0.004), macro-F1 from 0.094 to 0.044 (p = 0.04). In
    within_book Ukrainian is ahead by 0.049 (was 0.025).
  - *Normalization* (§17): on unseen books logreg now loses 0.014 with it
    (p = 0.02; was 0.009, p = 0.07). For char_svm it still changes nothing.
  - *Two-block fusion* (§25): `fusion_weighted` is no longer significantly
    behind char_svm: −0.021 (p = 0.01) → −0.014 (p = 0.08). Averaging still
    is (−0.027, p = 0.006).
  - *The stacking collapse* (§25) is gone: `fusion_stacking` recognizes 76% of
    the Ukrainka chunks (was 14%) and is level with char_svm (+0.003,
    p = 0.51; was −0.062, p < 0.0001). So StyloMetrix still adds no
    significant gain on unseen Ukrainian books, whatever the strategy.
- **Conclusions that stay:** char_svm is the best single method by rank;
  dropping PartOfSpeech costs nothing (+0.010 without it, p = 0.08); the
  order of the two strongest StyloMetrix groups (Grammar, Lexical) and the
  plateau lengths. Syntactic now ranks above PartOfSpeech.
- **Lesia Ukrainka** is still the weakest author, now for reasons in the corpus
  and not a wrong label: cross recall 0.67 (char_svm), 0.69 (neural), 0.33
  (StyloMetrix); before 0.46, 0.47 and 0.43, partly on other texts. Her class is almost only
  verse drama, so attribution of her prose (`chashka`, 0.15–0.49) stays
  unreliable. More of her prose is a goal of the corpus growth step.
- **Earlier sections** keep the numbers of their time. The Ukrainian numbers of
  §12–§26, and of anything published from them, include the wrong label.
