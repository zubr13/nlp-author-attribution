"""Download and clean the EN and UK corpora.

Idempotent: already-downloaded files are skipped. Running this script twice
is a no-op (modulo re-cleaning if you manually deleted files).

- English books are fetched from Project Gutenberg as plain text, with the
  standard ``*** START/END OF ... ***`` wrappers stripped.
- Ukrainian books are fetched from Ukrainian Wikisource via the MediaWiki API,
  one file per work from its chapter subpages.
- After downloading, ``corpus_manifest.json`` is rebuilt (see
  ``authorship/corpus/manifest.py``). ``--verify-sources`` re-fetches every
  source and records whether it still matches the local file.
"""

from __future__ import annotations

import argparse
import logging
import sys

from authorship import logs, paths
from authorship.corpus import download
from authorship.corpus.manifest import build_manifest, write_manifest

log = logging.getLogger("download_corpus")


def main(argv: list[str] | None = None) -> int:
    logs.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["en", "uk"], help="download only one language")
    p.add_argument(
        "--manifest-only",
        action="store_true",
        help="skip downloads; only rebuild corpus_manifest.json from local files",
    )
    p.add_argument(
        "--verify-sources",
        action="store_true",
        help="re-fetch every source and record in the manifest whether it still "
        "matches the local file (slow, needs network; local files are not changed)",
    )
    args = p.parse_args(argv)
    langs = ("en", "uk") if args.only is None else (args.only,)

    provenance: dict[str, dict] = {}
    if not args.manifest_only:
        if "en" in langs:
            log.info("downloading English corpora from Project Gutenberg")
            provenance |= download.download_english()
        if "uk" in langs:
            log.info("downloading Ukrainian corpora from Wikisource")
            provenance |= download.download_ukrainian()

    manifest = build_manifest(provenance)
    if args.verify_sources:
        manifest = build_manifest(download.verify_sources(manifest, langs), previous=manifest)
    write_manifest(manifest)

    log.info("English totals (words): %s", download.corpus_stats(paths.EN_DIR))
    log.info("Ukrainian totals (words): %s", download.corpus_stats(paths.UK_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())
