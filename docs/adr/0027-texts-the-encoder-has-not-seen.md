# 0027. Texts the encoder cannot have read, next to texts it has read

- **Status:** Accepted (2026-12-24); the authors are a provisional choice
- **Source:** plan step 5; `authorship/corpus/columns.py`, `authorship/corpus/kobza.py`, `authorship/runs/unseen.py`, `configs/unseen/columns.yaml`
- **Quality attributes:** validity of the evaluation, reproducibility, security

## Context
The neural model and the hybrid look strong on Ukrainian books, but the
encoder may have read those books before (ADR 0025, 0026). An accuracy on
texts written after the encoder is not enough to settle this: columns differ
from novels, so a lower or higher number could come from the genre.

## Decision
- **Two sets of texts by the same authors.** *Unseen*: published after
  2025-05-30, the day the weights of Modern-LiBERTa were uploaded. *Read*:
  published by 2024-04-30, and the page itself is listed in Kobza, the
  model's public training corpus. Each author has the same number of texts in
  both sets, the newest first.
- **The question is a difference.** Every method is trained and tested within
  one set, on five folds of whole texts. The char SVM has no pre-training, and
  StyloMetrix takes only tags from its parser. If prior reading helps the
  encoder, its margin over them is smaller on the unseen texts. `change` in
  `margins.csv` is that difference, with a bootstrap over whole texts.
- **Fixed before any result:** the dates, the lengths, the two sets of authors
  and three margins: neural over char SVM, neural over StyloMetrix, and
  `hybrid_weighted` over char SVM.
- **Authors:** Prokhasko, Vynnychuk, Portnykov and Sodomora (Zbruch) and
  Makarov (Ukrainskyi Tyzhden). They were proposed by Claude and are not
  confirmed, so they live in the config only: another author is another line
  there. The four Zbruch authors are also reported alone (`zbruch`), because
  one author from another magazine can be recognized by the magazine.
- **Cleaning:** quotation marks, apostrophes, dashes and spaces get one form,
  because a magazine sets them, not the author. Paragraphs that are verse, a
  whole quotation, Russian, in italics throughout (epigraphs, editors' notes),
  or a caption or credit are dropped, and so are interviews. A title that
  occurs in both sets is taken for a reprint and left out.
- **The texts are copyrighted** and stay in the git-ignored
  `columns_dataset/`. `columns_manifest.json` holds the link, title, date and
  SHA-256 of each, and its entry in Kobza. The pages are fetched at the pace
  the sites' `robots.txt` asks for.
- **Direct check of the books:** `authorship unseen books` counts the
  Wikisource pages of our Ukrainian books that Kobza lists.

## Alternatives considered
- Unseen texts only: cannot tell prior reading from genre.
- Old texts chosen by date only: an old text is not certainly one the encoder
  read. The lookup makes it certain for the listed page.
- Training on the books and testing on columns: no living author wrote both,
  and it would mix genre with prior reading.

## Consequences
- **The threat of ADR 0025 and 0026 is smaller, not gone.** A large advantage
  from prior reading is ruled out for columns. Three limits remain:
  - The intervals still allow the neural margin to be about 0.035 smaller on
    unseen texts (five authors) or 0.015 (Zbruch).
  - A column is on the web once or a few times. A classic novel is there in
    many copies, so the encoder may remember it better, and 9 of our 22
    Ukrainian books are listed in Kobza.
  - Columns are easy: from 200 words the char SVM and the neural model are at
    0.94–0.99, which leaves little room for a difference to show.
- The claim about the hybrid now has support on texts the encoder cannot have
  read, but only at short lengths, and on another genre than the books.
- The texts cannot be published, so CI does not repeat this experiment. It
  recomputes `summary.csv` and `margins.csv` from the committed predictions.
  A page that a magazine removes or edits cannot be collected again; the
  checksums show it.
- The five authors are men of one literary scene, and four write for one
  magazine. Whether any text was written or edited with AI is unknown.
- Each author's subjects may have changed between the periods. The char SVM and
  StyloMetrix meet the same change, which is why margins are compared.

## Measured effect
558 texts, 279 in each set: 79 each by Prokhasko and Vynnychuk, 61 by
Portnykov, 31 by Makarov and 29 by Sodomora. No two texts share more than 5% of
their 8-word sequences. Lengths of 100–400 words, pooled.

- **Accuracy**, with 95% intervals over whole texts:

  | Method | Five authors: read | unseen | Zbruch: read | unseen |
  |---|---:|---:|---:|---:|
  | Char SVM | 0.940 | 0.956 | 0.968 | 0.960 |
  | StyloMetrix, logistic regression | 0.837 | 0.864 | 0.897 | 0.904 |
  | **Neural, logistic regression** | **0.963** (0.949–0.976) | **0.966** (0.951–0.978) | **0.980** (0.968–0.990) | **0.972** (0.959–0.984) |
  | `hybrid_weighted` | 0.965 | 0.966 | 0.980 | 0.974 |
  | `hybrid_char_neural` | 0.965 | 0.966 | 0.980 | 0.973 |

- **The margins**, and their change from read to unseen texts:

  | Margin | Set | Read | Unseen | Change | p |
  |---|---|---:|---:|---|---:|
  | Neural over char SVM | five authors | +0.023 | +0.009 | −0.014 (−0.035 to 0.008) | 0.20 |
  | | Zbruch | +0.012 | +0.012 | 0.000 (−0.015 to 0.015) | 0.96 |
  | Neural over StyloMetrix | five authors | +0.126 | +0.101 | −0.025 (−0.059 to 0.008) | 0.14 |
  | | Zbruch | +0.083 | +0.068 | −0.014 (−0.039 to 0.010) | 0.23 |
  | Hybrid over char SVM | five authors | +0.025 | +0.010 | −0.015 (−0.036 to 0.006) | 0.15 |
  | | Zbruch | +0.012 | +0.013 | +0.002 (−0.013 to 0.017) | 0.84 |

  Macro-F1 gives the same picture. No change is significant. With five authors
  the margins are smaller on unseen texts because the other two methods do
  better there, not because the neural model does worse.
- **On unseen texts alone** the neural model beats StyloMetrix clearly in both
  sets of authors. It beats the char SVM by 0.012 (0.002 to 0.021) in the Zbruch
  set; with five authors the 0.009 is not significant (−0.004 to 0.023). The
  hybrid's lead over the char SVM is +0.013 (0.004 to 0.023) and +0.010 (−0.003 to
  0.023).
- **The hybrid is almost the neural model here:** the neural block has a mean
  weight of 0.95, and is alone in 82 of the 140 rounds. StyloMetrix again adds
  nothing: without it the accuracy is the same.
- **Books in Kobza:** 9 of the 22 Ukrainian books have at least one Wikisource
  page of our edition listed there; `perekhresni_stezhky` has 41. The other 13
  may still be in it from another site, or in the parts of Kobza without
  links.
- **Cost:** looking up the pages took 10 minutes, downloading about 2 hours,
  because Zbruch asks for 10 seconds between pages, and the vectors of both
  extractors about an hour on 4 CPUs.
- **Cost of the change** (`se-quality 081c9cf..`): four new modules (collecting,
  the look-up, the run and its command) and 1 new test file. Outside them, 5 files in
  `authorship/` changed. The extractors, cache, models and evaluation are used
  as they are: `text_folds` builds a split in the format of `cross_book`. No
  layer violation.
