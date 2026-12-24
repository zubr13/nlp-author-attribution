# 0025. A neural extractor: frozen Modern-LiBERTa embeddings behind the Extractor protocol

- **Status:** Accepted (2026-12-22)
- **Source:** plan step 3; `authorship/extractors/neural.py`, `authorship/extractors/registry.py`, `authorship/config.py`, `requirements.lock`
- **Quality attributes:** modifiability (scenario M1), reproducibility, security, performance efficiency

## Context
The hybrid method needs a neural block, and the project had no neural result
yet. ADR 0015 claimed that a new extractor needs only a spec and jobs; no
second extractor had tested that claim. Both commands also built the
StyloMetrix spec by name.

## Decision
- **Features:** the mean of the last hidden states of
  [Modern-LiBERTa large](https://huggingface.co/Goader/modern-liberta-large)
  (Haltiuk and Smywiński-Pohl, UNLP 2025; 410M parameters, CC BY 4.0) over a
  chunk's tokens: 1,024 features. The encoder is frozen, so no label of the
  corpus reaches the features and one cached vector serves every split.
- **Context:** the model reads 8,192 tokens and a 3,000-word chunk has about
  5,000, so every chunk of the grid fits in one window. Longer ones are cut
  into windows, and the mean is taken over all tokens.
- **One chunk at a time, no padding:** a vector never depends on which other
  chunks were missing. On the CPU, batches were not faster.
- **Pinned model:** the spec holds the commit and the SHA-256 of the three
  files used; `download` checks them before loading. The model's repository
  asks for `trust_remote_code` for its tokenizer. That code is not run: it
  only wraps SentencePiece and adds `<cls>` and `<sep>`, which the extractor
  does itself.
- **bfloat16** for the matrix products (autocast), named in the spec.
- **`extractors/registry.py`** lists the extractors, and `--extractor` of
  `experiment` and `baselines` picks one. Results of another extractor than
  StyloMetrix go to `results/<extractor>/`.
- **Dependencies:** `transformers`, `sentencepiece` and `huggingface-hub`,
  with 8 packages they need. Only click and idna had to move (8.3.3 → 8.4.2,
  3.15 → 3.18); every other package keeps its version and hashes.

## Alternatives considered
- Fine-tuning the encoder per split: likely stronger, but 3 to 5 trainings
  per length and mode, impractical without a GPU, and with about 30 training
  chunks per author at the long lengths.
- Encoding each book once and pooling per chunk, as StyloMetrix parses are
  shared (ADR 0012): about 4 times cheaper, but a chunk's vector would then
  carry the text around it, including neighbouring training chunks in
  within_book.
- float32: about 2.3 times slower here (795 s against 351 s for the chunks
  of 100, 300 and 500 words), and it changes 4 of the 1,012 test predictions
  of the logistic regression at those lengths.
- An older `transformers` (5.17) that leaves click and idna alone: it has a
  published vulnerability (CVE-2026-145808), fixed in 5.25.

## Consequences
- The embeddings have 1,024 unnamed dimensions. Group importance and
  ablations by group say nothing about them; the hybrid keeps StyloMetrix for
  explanations.
- **Threat to validity:** the encoder's training corpus (Kobza) contains
  UberText 2.0, which has a fiction part, and large web crawls. The books of
  this corpus are public domain and online, so the encoder has probably seen
  some of them, test books included. It never saw author labels, but its
  results on these authors may be better than on unpublished texts. A corpus
  of texts newer than the model would measure that. *Measured in ADR 0027:*
  on magazine columns its accuracy is the same on texts it has read and on
  texts it cannot have read.
- English has no encoder here; `--extractor neural` needs `--only uk`.

## Measured effect
- **Protocol (ADR 0015):** the claim holds. `base.py`, `cache.py`,
  `splits.py`, `evaluation.py` and `stats.py` did not change. The commands
  had StyloMetrix written into them, which cost +48 / −12 lines in 6 files.
  This is paid once: a third extractor is a module and a registry entry.
- **Model check:** the loaded encoder and tokenization give the three
  probabilities published in the model card's fill-mask example (0.3427,
  0.2177, 0.1607).
- **Cost:** 3,365 chunks in 1 h 36 min with 2 workers on 4 CPUs (Xeon,
  2.1 GHz, AMX), about 2.6 GB of memory each.
- **Accuracy**, Ukrainian, mean over the 19 lengths:

  | Method | within_book | cross_book |
  |---|---:|---:|
  | Char n-grams + SVM | 0.970 | 0.856 |
  | Neural + logistic regression | 0.961 | 0.826 |
  | Neural + Random Forest | 0.915 | 0.767 |
  | StyloMetrix + logistic regression | 0.847 | 0.718 |

  On unseen books, neural beats StyloMetrix with the same classifier by
  0.109 (18 of 19 lengths, Wilcoxon p < 0.0001; 9 lengths significant on
  their own, McNemar with Holm). It is 0.029 behind the char SVM (lower at 16
  of 19 lengths, p = 0.003), with no single length significant.
- **Room for the hybrid (step 4):** the neural model is right on 139 of the
  375 cross_book test chunks the char SVM gets wrong; StyloMetrix on 101. A
  perfect choice between char SVM and neural would reach 0.909, against 0.895
  with StyloMetrix and 0.922 with all three. These are upper bounds, not
  results.

**After the corpus correction of 2026-12-23** (NOTES §27; the table above has
the old labels): cross_book accuracy is 0.872 for neural with logistic
regression and 0.877 for the char SVM, a difference that is no longer
significant (−0.003, p = 0.76). Neural beats StyloMetrix by 0.149. It is right
on 176 of the 326 chunks the char SVM gets wrong (StyloMetrix on 103), and at
least one of the three is right on 95.7%.
