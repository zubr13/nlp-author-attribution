# 0023. The feature cache is published as release assets, not committed

- **Status:** Accepted (2026-12-22)
- **Source:** plan step 1b; `authorship/runs/feature_cache.py`, `authorship/cli/cache.py`, `results/feature_cache.json`, CI
- **Quality attributes:** reproducibility (exact check in CI), performance (setup time of a new environment); also security (downloaded data)

## Context
The feature cache (`results/features/<language>/<extractor id>/`) is
git-ignored: it is derived data, and ADR 0022 showed that it regenerates
from the corpus and the locked environment. Rebuilding it costs about five
hours of CPU, though, so a fresh environment (a CI runner, a cloud
workspace, a new machine) could not run the exact reproduction tests, which
skipped in CI. The StyloMetrix cache is 5.3 MB in four folders (two
languages, raw and normalized texts). The neural extractor of plan step 3
will add about 75 MB per model, and every corpus version (step 10) or
extractor change adds new folders.

## Decision
- The cache stays out of git. Each cache folder is published as one asset of
  a GitHub release, `features-<language>-<extractor id>.tar.gz`; the first
  release is `features-2026-12-22`, on the commit whose results it produced.
- `results/feature_cache.json`, in git, names the release and the size and
  SHA-256 of every asset.
- `authorship cache pack` writes the archives byte-reproducibly (sorted
  members, no times or owners) and rewrites the manifest;
  `authorship cache fetch` downloads every asset over https, checks its
  checksum before unpacking, and unpacks only the expected regular files.
  Folders that already exist are kept (`--force` replaces them).
- CI fetches the cache before the slow tests, so the exact reproduction of the
  committed results now runs on every push.

## Alternatives considered
- Commit the cache: simplest, and versioned with the code. But it is binary
  derived data that git cannot diff, every new extractor version would stay
  in history for good, and the neural caches of step 3 would make it a
  repository of model outputs. One rule for all extractor caches is easier to
  defend than an exception for the small one.
- Git LFS: keeps the files with the commits, but needs LFS on every clone and
  counts against the LFS quota; release assets need nothing but https.
- Regenerate in every environment: five hours per fresh runner or workspace,
  and beyond the time and memory of a CI job.

## Consequences
- A new environment is ready in seconds: clone, install, `authorship cache
  fetch`. Regeneration remains the reproducibility claim; the asset is a
  shortcut whose checksum says it is the same data.
- An extractor change gives a new folder name, so a new release adds assets;
  published assets are never changed.
- The cache is public, like the repository; it holds only numeric features
  of public-domain texts, indexed by text hash.
- The repository name is in `authorship/cli/cache.py` as the default for
  `pack`; a fork publishes with `--repository`.

## Measured effect
- Four assets, 4.1 MB compressed (5.3 MB unpacked); packing twice gives
  identical archives; fetching from the release into an empty folder gives
  files identical to the local cache.
- CI run `51066978947` (linux/amd64 runner): the cache is fetched in about a
  second and all 17 slow tests pass, the 12 cached-results reproduction tests
  among them, which were skipped before. The committed results are thus
  reproduced exactly on a machine other than the one that computed them.
