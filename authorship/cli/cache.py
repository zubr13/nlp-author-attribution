"""The feature cache as release assets (``results/feature_cache.json``, ADR 0023).

    authorship cache fetch                  # download, verify and unpack the published cache
    authorship cache pack --release TAG --out DIR
                                            # archives of every local cache folder, and the manifest

``fetch`` keeps folders that already hold vectors (``--force`` replaces
them). ``pack`` is for publishing a new cache: upload the archives in DIR as
the assets of release TAG (``gh release create TAG DIR/*.tar.gz``) and commit
the manifest it rewrites.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from authorship import logs, paths
from authorship.runs import feature_cache

log = logging.getLogger("cache")

REPOSITORY = "zubr13/nlp-author-attribution"


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fetch", help="download, verify and unpack the published cache")
    f.add_argument("--force", action="store_true", help="replace cache folders that already exist")
    k = sub.add_parser("pack", help="archive every local cache folder and rewrite the manifest")
    k.add_argument("--release", required=True, help="tag of the GitHub release the archives go to")
    k.add_argument("--out", required=True, help="folder for the archives")
    k.add_argument("--repository", default=REPOSITORY, help="GitHub owner/name (default: %(default)s)")
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    args = build_parser(prog).parse_args(argv)
    if args.action == "fetch":
        manifest = feature_cache.load_manifest()
        fetched = feature_cache.fetch(manifest, force=args.force)
        log.info("fetched %d of %d cache folders from release %s", len(fetched), len(manifest["assets"]), manifest["release"])
        for prefix in fetched:
            log.info("  %s", prefix)
        return 0
    dirs = feature_cache.cache_dirs()
    if not dirs:
        log.error("no cache folders under %s", paths.FEATURES_DIR)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    packed = {d: feature_cache.pack(d) for d in dirs}
    for d, data in packed.items():
        (out / feature_cache.asset_name(d)).write_bytes(data)
    manifest = feature_cache.build_manifest(args.release, args.repository, dirs, packed)
    feature_cache.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("wrote %d archives to %s and %s", len(dirs), out, feature_cache.MANIFEST.relative_to(paths.ROOT))
    return 0
