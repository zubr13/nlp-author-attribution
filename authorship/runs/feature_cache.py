"""The feature cache as release assets: packed here, fetched anywhere (ADR 0023).

The cache (``results/features/<language>/<extractor id>/``) is derived data:
it regenerates from the corpus and the locked environment (ADR 0022), so it
stays out of git. Rebuilding it takes about five hours of CPU, so each cache
folder is also published as one asset of a GitHub release, and
``results/feature_cache.json`` (in git) names the release and the SHA-256 of
every asset. A folder name is its extractor version, so a changed extractor
gives a new folder and a new asset, never a changed one.

``pack`` writes the archives byte-reproducibly (sorted members, no times or
owners), so packing the same cache again gives the same checksums.
``fetch`` downloads each asset, checks its checksum, and unpacks only regular
files inside the expected folder.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

from authorship import paths

MANIFEST = paths.RESULTS_DIR / "feature_cache.json"
FILES = ("extractor.json", "schema.json", "vectors.parquet")

Opener = Callable[[str], bytes]


def cache_dirs(root: Path = paths.FEATURES_DIR) -> list[Path]:
    """Every complete cache folder under ``root``, sorted."""
    return sorted(p.parent for p in root.glob("*/*/vectors.parquet"))


def member_prefix(cache_dir: Path) -> str:
    """``<language>/<extractor id>``: the folder's path inside the archive and under ``results/features/``."""
    return f"{cache_dir.parent.name}/{cache_dir.name}"


def asset_name(cache_dir: Path) -> str:
    return f"features-{cache_dir.parent.name}-{cache_dir.name}.tar.gz"


def pack(cache_dir: Path) -> bytes:
    """A gzipped tar of the folder's files that depends only on their contents."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in FILES:
            data = (cache_dir / name).read_bytes()
            info = tarfile.TarInfo(f"{member_prefix(cache_dir)}/{name}")
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


def unpack(data: bytes, prefix: str, dest: Path = paths.FEATURES_DIR) -> None:
    """Extract an archive made by :func:`pack`, refusing anything but its regular files under ``prefix``."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = tar.getmembers()
        allowed = {f"{prefix}/{name}" for name in FILES}
        bad = [m.name for m in members if not m.isfile() or m.name not in allowed]
        if bad or len(members) != len(FILES):
            raise ValueError(f"unexpected archive contents for {prefix}: {bad or [m.name for m in members]}")
        tar.extractall(dest, filter="data")  # noqa: S202 (members checked above)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_manifest(release: str, repository: str, dirs: list[Path], packed: dict[Path, bytes]) -> dict:
    return {
        "release": release,
        "base_url": f"https://github.com/{repository}/releases/download/{release}/",
        "assets": [
            {
                "path": (paths.FEATURES_DIR / member_prefix(d)).relative_to(paths.ROOT).as_posix(),
                "file": asset_name(d),
                "bytes": len(packed[d]),
                "sha256": sha256(packed[d]),
            }
            for d in dirs
        ],
    }


def download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-https URL: {url}")
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (https only, checked above)
        return response.read()


def fetch(
    manifest: dict, dest: Path = paths.FEATURES_DIR, opener: Opener = download, force: bool = False
) -> list[str]:
    """Download, verify and unpack every asset of ``manifest``; return what was fetched.

    A folder that already has its vectors is kept unless ``force``: it may be a
    local rebuild, and the extractor id in its name already says what it holds.
    """
    fetched = []
    for asset in manifest["assets"]:
        prefix = Path(asset["path"]).relative_to(paths.FEATURES_DIR.relative_to(paths.ROOT)).as_posix()
        if (dest / prefix / "vectors.parquet").is_file() and not force:
            continue
        data = opener(manifest["base_url"] + asset["file"])
        if sha256(data) != asset["sha256"]:
            raise ValueError(f"{asset['file']}: checksum mismatch, nothing unpacked")
        unpack(data, prefix, dest)
        fetched.append(prefix)
    return fetched


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
