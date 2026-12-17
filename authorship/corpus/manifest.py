"""Build ``corpus_manifest.json``: one record per corpus file with its
metadata (from ``books.py``), content hash and source provenance.

The manifest is rebuilt from the files on disk on every call. Provenance and
``downloaded_at`` are carried over from the previous manifest while a file's
sha256 is unchanged; a file whose content changed loses them unless the
caller passes fresh provenance for it.

``corpus_version`` hashes only paths and text hashes, so editing metadata in
``books.py`` does not change it, while any change to a text does.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, UTC
from pathlib import Path
from collections.abc import Iterator

from authorship import paths
from authorship.corpus.books import ENGLISH, GENRES, UKRAINIAN, gutenberg_page_url, wikisource_page_url

MANIFEST_PATH = paths.CORPUS_MANIFEST
CORPORA = {
    "en": (paths.EN_DIR, ENGLISH),
    "uk": (paths.UK_DIR, UKRAINIAN),
}

log = logging.getLogger(__name__)


def utc_timestamp(ts: float | None = None) -> str:
    dt = datetime.now(UTC) if ts is None else datetime.fromtimestamp(ts, UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relpath(path: Path) -> str:
    return path.relative_to(paths.ROOT).as_posix()


def book_entries(langs: tuple[str, ...] = ("en", "uk")) -> Iterator[tuple[str, str, dict, Path]]:
    """Yield ``(lang, author, book_config, path)`` for every configured book."""
    for lang in langs:
        root, config = CORPORA[lang]
        for author, books in config.items():
            for book in books:
                yield lang, author, book, root / author / f"{book['name']}.txt"


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    if not path.exists():
        return {"corpus_version": None, "books": []}
    return json.loads(path.read_text(encoding="utf-8"))


def corpus_version(books: list[dict]) -> str:
    lines = "\n".join(f"{b['path']} {b['sha256']}" for b in sorted(books, key=lambda b: b["path"]))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()[:16]


def current_corpus_version() -> str:
    """``corpus_version`` of the configured texts as they are on disk now."""
    return corpus_version(
        [
            {"path": relpath(path), "sha256": file_sha256(path)}
            for _, _, _, path in book_entries()
            if path.exists()
        ]
    )


def corpus_state() -> dict:
    """The ``corpus`` section of a run record: the version of the texts on disk
    and whether ``corpus_manifest.json`` describes them."""
    version = current_corpus_version()
    matches = load_manifest().get("corpus_version") == version
    if not matches:
        log.warning(
            "corpus_manifest.json does not describe the texts on disk "
            "(corpus_version %s); run `python download_corpus.py --manifest-only`",
            version,
        )
    return {"corpus_version": version, "manifest_matches": matches}


def _source_fields(book: dict) -> dict:
    if book["source"] == "gutenberg":
        return {
            "edition": f"Project Gutenberg eBook #{book['id']}",
            "source_url": gutenberg_page_url(book["id"]),
        }
    return {"edition": book["title"], "source_url": wikisource_page_url(book["title"])}


def _warn_unconfigured_files(configured: set[str]) -> None:
    for root, _ in CORPORA.values():
        for path in sorted(root.glob("*/*.txt")):
            if relpath(path) not in configured:
                log.warning("manifest: %s is on disk but not in books.py; skipped", relpath(path))


def build_manifest(
    provenance: dict[str, dict] | None = None, previous: dict | None = None
) -> dict:
    """Manifest for all configured books present on disk.

    ``provenance`` maps a relative path to a fresh provenance record; a record
    with ``status == "downloaded"`` also sets ``downloaded_at``.
    """
    provenance = provenance or {}
    previous = load_manifest() if previous is None else previous
    prev_by_path = {b["path"]: b for b in previous.get("books", [])}

    books: list[dict] = []
    configured: set[str] = set()
    for lang, author, book, path in book_entries():
        rel = relpath(path)
        configured.add(rel)
        if not path.exists():
            log.warning("manifest: %s is configured but missing on disk", rel)
            continue
        if book["genre"] not in GENRES:
            raise ValueError(f"{rel}: unknown genre {book['genre']!r}; expected one of {sorted(GENRES)}")

        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        prev = prev_by_path.get(rel, {})
        unchanged = prev.get("sha256") == sha
        fresh = provenance.get(rel)

        if fresh is not None and fresh.get("status") == "downloaded":
            downloaded_at = fresh["checked_at"]
        elif unchanged:
            downloaded_at = prev["downloaded_at"]
        else:
            downloaded_at = utc_timestamp(path.stat().st_mtime)

        if fresh is not None:
            prov = fresh
        elif unchanged:
            prov = prev.get("provenance")
        else:
            prov = None
            if prev.get("provenance"):
                log.warning("manifest: %s changed since the last manifest; provenance dropped", rel)

        entry = {
            "path": rel,
            "lang": lang,
            "author": author,
            "book": book["name"],
            "work": book["work"],
            "genre": book["genre"],
            "source": book["source"],
            **_source_fields(book),
            "words": len(raw.decode("utf-8", errors="replace").split()),
            "sha256": sha,
            "downloaded_at": downloaded_at,
            "provenance": prov,
        }
        if book.get("notes"):
            entry["notes"] = book["notes"]
        books.append(entry)

    _warn_unconfigured_files(configured)
    books.sort(key=lambda b: b["path"])
    return {"corpus_version": corpus_version(books), "books": books}


def write_manifest(manifest: dict, path: Path = MANIFEST_PATH) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(
        "wrote %s: %d books, corpus_version=%s",
        path.name,
        len(manifest["books"]),
        manifest["corpus_version"],
    )
