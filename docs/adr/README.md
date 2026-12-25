# Architecture Decision Records

Each significant decision about the system has a record: its context, the
decision, the alternatives, the consequences and its **measured effect**.
Records 0001–0018 were written retroactively in plan step 0.3 from the dated
sections of NOTES.md; later plan steps add their own. Start a new record from
[0000-template.md](0000-template.md) and add it to both tables below.

Ukrainian is the primary language of the system; English is a comparison
corpus run through the same pipeline.

## Index

| # | Decision | Date | NOTES.md |
|---|---|---|---|
| [0001](0001-chunk-sampling-and-fixed-seed.md) | Non-overlapping chunks, a per-author cap and one fixed seed | 2025-04 | §6, §9 |
| [0002](0002-within-book-and-cross-book-evaluation.md) | Two evaluation modes: within_book and cross_book | 2025-04-25 | §9 |
| [0003](0003-versioned-feature-cache.md) | Feature cache keyed by text hash and extractor version | 2026-10-29 | §10 |
| [0004](0004-corpus-manifest-and-version.md) | Corpus manifest, corpus_version, texts kept in git | 2026-10-29 | §11 |
| [0005](0005-saved-splits-and-overlap-exclusion.md) | Saved splits and exclusion of reprinted text | 2026-10-29 | §11–12 |
| [0006](0006-feature-selection-after-the-cache.md) | Feature selection on cached vectors | 2026-10-29 | §13 |
| [0007](0007-group-level-feature-importance.md) | Feature importance per group on unseen books | 2026-10-30 | §14 |
| [0008](0008-run-records.md) | A run record next to every output | 2026-10-30 | §15 |
| [0009](0009-statistics-on-saved-predictions.md) | Statistics from saved predictions only | 2026-10-30 | §16 |
| [0010](0010-text-normalization.md) | Normalization on windows counted on raw tokens | 2026-10-30 | §17–18 |
| [0011](0011-parallel-extraction-workers.md) | Parallel extraction workers, automatic device | 2026-10-30 | §19 |
| [0012](0012-parse-each-book-once.md) | Parse each book once | 2026-10-31 | §20 |
| [0013](0013-hash-pinned-lockfile.md) | Hash-pinned lockfile, minimal dependencies | 2026-10-31 | §21 |
| [0014](0014-validated-yaml-configs.md) | Validated YAML configs as saved command lines | 2026-10-31 | §22 |
| [0015](0015-layered-package-and-extractor-protocol.md) | Layered package, Extractor protocol, model registry | 2026-10-31 | §23 |
| [0016](0016-mlflow-as-an-index.md) | MLflow as an index, not the source of truth | 2026-10-31 | §24 |
| [0017](0017-late-fusion-with-swappable-strategies.md) | Late fusion with swappable strategies | 2026-11-01 | §25 |
| [0018](0018-hardened-corpus-downloader.md) | A hardened corpus downloader | 2025-04 | §6 |
| [0019](0019-ci-and-audit-policy.md) | CI, with the dependency audit as a separate gate | 2026-12-21 | plan 0.4 |
| [0020](0020-security-update-2026-12.md) | Fix new dependency advisories with the smallest lock change | 2026-12-21 | plan 0.4 |
| [0021](0021-installable-package-one-cli.md) | An installable package with one `authorship` command | 2026-12-21 | plan 1 |
| [0022](0022-docker-reference-environment.md) | The committed results are computed in the Docker environment (linux/amd64) | 2026-12-22 | plan 1a |
| [0023](0023-feature-cache-as-release-assets.md) | The feature cache is published as release assets, not committed | 2026-12-22 | plan 1b |
| [0024](0024-one-classification-pipeline.md) | One classification pipeline, and a thread limit per worker | 2026-12-22 | plan 2 |
| [0025](0025-neural-extractor.md) | A neural extractor: frozen Modern-LiBERTa embeddings behind the Extractor protocol | 2026-12-22 | plan 3 |
| [0026](0026-three-block-hybrid.md) | The hybrid: neural embeddings as a third fusion block, StyloMetrix kept to explain | 2026-12-23 | plan 4 |
| [0027](0027-texts-the-encoder-has-not-seen.md) | Texts the encoder cannot have read, next to texts it has read | 2026-12-24 | plan 5 |
| [0028](0028-readable-base-neural-correction.md) | Decisions as a sum: a readable base, corrected by the neural model | 2026-12-24 | plan 6 |
| [0029](0029-topic-change-without-topic-labels.md) | Topic change, tested by how alike two texts are and not by topic labels | 2026-12-25 | plan 7 |

## Decisions and quality attributes

Attributes as defined in [docs/quality-model.md](../quality-model.md).
● = the main attribute the decision serves, ○ = also affected.

| # | Modifiability | Modularity | Testability | Reproducibility | Performance | Security | Usability | Transparency | Validity* |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0001 | | | ○ | ● | | | | | ● |
| 0002 | | | | | | | | | ● |
| 0003 | ○ | | | ● | ● | | | | |
| 0004 | | | | ● | | | | ○ | |
| 0005 | | | | ● | | | | | ● |
| 0006 | ○ | | | | ● | | | ○ | |
| 0007 | | | | | | | | ● | ○ |
| 0008 | | | | ● | | ○ | | ○ | |
| 0009 | ○ | | | | ● | | | | ● |
| 0010 | | | | ○ | | | | | ● |
| 0011 | | | | | ● | | | | |
| 0012 | | | | ○ | ● | | | | |
| 0013 | | | | ● | | ● | | | |
| 0014 | | | ○ | ● | | ○ | ● | | |
| 0015 | ● | ● | ● | | | | | | |
| 0016 | | ○ | | ○ | | ○ | ● | | |
| 0017 | ● | | | | | | | | ● |
| 0018 | | | | | | ● | | | |
| 0019 | | | ● | ● | | ● | | | |
| 0020 | | | | ○ | | ● | | | |
| 0021 | ○ | ● | ○ | | | | ● | | |
| 0022 | | | ○ | ● | ○ | | | | ● |
| 0023 | | | ● | ● | ○ | ○ | | | |
| 0024 | ● | ● | ○ | | ● | | | | |
| 0025 | ● | | | ● | ○ | ● | | | ○ |
| 0026 | ● | | | | | | | ○ | ● |
| 0027 | | | | ○ | | ○ | | | ● |
| 0028 | ○ | | ○ | | | | | ● | ● |
| 0029 | ○ | | | | | | | ○ | ● |

\* **Validity** of the evaluation (that the measured accuracy means what it
claims): a property of the method rather than an ISO/IEC 25010
characteristic, kept here because several software decisions exist to
protect it. It is closest to 25010's functional correctness.
