"""Download and clean the EN and UK corpora (``download_corpus.py``).

Idempotent: already-downloaded files are skipped.

- English books are fetched from Project Gutenberg as plain text, with the
  standard ``*** START/END OF ... ***`` wrappers stripped.
- Ukrainian books are fetched from Ukrainian Wikisource via the MediaWiki API.
  For each configured work we enumerate chapter subpages, fetch rendered HTML
  per page, strip navigation / editorial furniture with BeautifulSoup and
  concatenate the text into one file.

Application Security Requirement: boundary validation on all network inputs
(length caps, allow-listed hosts, timeouts) and UTF-8 safe decoding to avoid
injection and resource exhaustion from remote fetches.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from collections.abc import Iterable
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from authorship.paths import EN_DIR, UK_DIR
from authorship.corpus.books import (
    ENGLISH,
    UKRAINIAN,
    gutenberg_url,
    wikisource_api_url,
    wikisource_revision_at_url,
    wikisource_subpages_url,
)
from authorship.corpus.manifest import (
    book_entries,
    file_sha256,
    relpath,
    utc_timestamp,
)

REQUEST_TIMEOUT = 30
MAX_RESPONSE_BYTES = 20 * 1024 * 1024  # 20 MB per request
USER_AGENT = "dissertation-text-length-2/1.0 (research; contact: local)"
ALLOWED_HOSTS = {"www.gutenberg.org", "uk.wikisource.org"}
WIKISOURCE_DELAY = 0.8  # Respect the MediaWiki API (max ~1 req/sec per client).
MAX_RETRIES = 6

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})

log = logging.getLogger(__name__)


def _safe_get(url: str) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"refused to fetch non-allow-listed url: {url!r}")

    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            with SESSION.get(url, timeout=REQUEST_TIMEOUT, stream=True) as resp:
                if resp.status_code in (429, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt
                    log.warning("transient %s on %s; sleeping %.1fs (attempt %d/%d)",
                                resp.status_code, url, sleep_s, attempt + 1, MAX_RETRIES)
                    time.sleep(min(sleep_s, 30))
                    continue
                resp.raise_for_status()
                chunks: list[bytes] = []
                received = 0
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > MAX_RESPONSE_BYTES:
                        raise ValueError(f"response too large for {url!r}")
                    chunks.append(chunk)
                return b"".join(chunks)
        except requests.RequestException as exc:
            last_exc = exc
            sleep_s = min(2 ** attempt, 30)
            log.warning("request error on %s: %s; retrying in %.1fs", url, exc, sleep_s)
            time.sleep(sleep_s)
    raise RuntimeError(f"exhausted retries for {url!r}: {last_exc}")


def _safe_get_json(url: str) -> dict:
    raw = _safe_get(url)
    import json

    return json.loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# Project Gutenberg
# ---------------------------------------------------------------------------

GUTEN_START_RE = re.compile(
    r"^\s*\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
GUTEN_END_RE = re.compile(
    r"^\s*\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
GUTEN_RELEASE_RE = re.compile(
    r"^\s*Release date:\s*(.+?)\s*\[e(?:Book|Text) #\d+\]", re.IGNORECASE | re.MULTILINE
)
GUTEN_UPDATED_RE = re.compile(
    r"^\s*Most recently updated:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE
)


def _strip_gutenberg_wrappers(text: str) -> str:
    start = GUTEN_START_RE.search(text)
    end = GUTEN_END_RE.search(text)
    body = text
    if start is not None:
        body = body[start.end():]
    if end is not None:
        end2 = GUTEN_END_RE.search(body)
        if end2 is not None:
            body = body[: end2.start()]
    return body.strip()


def _gutenberg_header_info(text: str) -> dict:
    start = GUTEN_START_RE.search(text)
    header = text[: start.start()] if start else text[:5000]
    release = GUTEN_RELEASE_RE.search(header)
    updated = GUTEN_UPDATED_RE.search(header)
    return {
        "release_date": release.group(1) if release else None,
        "last_updated": updated.group(1) if updated else None,
    }


def download_gutenberg(book_id: int) -> tuple[str, dict]:
    """Return the stripped text and the release / last-updated dates from its header."""
    url = gutenberg_url(book_id)
    raw = _safe_get(url)
    text = raw.decode("utf-8", errors="replace")
    return _strip_gutenberg_wrappers(text), _gutenberg_header_info(text)


# ---------------------------------------------------------------------------
# Ukrainian Wikisource
# ---------------------------------------------------------------------------

_NATURAL_SORT_RE = re.compile(r"(\d+)|([IVXLCDM]+)")


def _roman_to_int(s: str) -> int:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s.upper()):
        v = vals.get(ch, 0)
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total


def _sort_key(title: str) -> tuple:
    parts = []
    for m in _NATURAL_SORT_RE.finditer(title):
        arabic, roman = m.groups()
        if arabic is not None:
            parts.append(int(arabic))
        elif roman is not None:
            parts.append(_roman_to_int(roman))
    return (tuple(parts), title)


def _wikisource_list_subpages(title: str) -> list[str]:
    url = wikisource_subpages_url(title)
    data = _safe_get_json(url)
    pages = data.get("query", {}).get("allpages", [])
    titles = [p["title"] for p in pages if isinstance(p, dict) and "title" in p]
    titles.sort(key=_sort_key)
    return titles


def _wikisource_fetch_page(title: str) -> tuple[str, int | None] | None:
    """Rendered HTML of ``title`` and the revision id it was rendered from."""
    url = wikisource_api_url(title)
    data = _safe_get_json(url)
    parse = data.get("parse")
    if not parse:
        return None
    html = parse.get("text")
    if isinstance(html, dict):
        html = html.get("*")
    if not isinstance(html, str):
        return None
    revid = parse.get("revid")
    return html, revid if isinstance(revid, int) else None


def _wikisource_revid_at(title: str, timestamp: str) -> int | None:
    """Revision of ``title`` that was current at ``timestamp``, if the page existed then."""
    data = _safe_get_json(wikisource_revision_at_url(title, timestamp))
    pages = data.get("query", {}).get("pages", [])
    if not pages or not isinstance(pages[0], dict):
        return None
    revisions = pages[0].get("revisions") or []
    revid = revisions[0].get("revid") if revisions and isinstance(revisions[0], dict) else None
    return revid if isinstance(revid, int) else None


def _extract_prose(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for selector in [
        "table",
        "div.noprint",
        "sup.reference",
        "span.mw-editsection",
        "div.mw-parser-output > div.toc",
        "div.mw-headline-anchor",
        "div.printfooter",
        "div.navigation-not-searchable",
        "div.ws-noexport",
        "div.mw-indicators",
        "style",
        "script",
    ]:
        for el in soup.select(selector):
            el.decompose()
    container = soup.select_one("div.mw-parser-output") or soup
    lines: list[str] = []
    for el in container.find_all(["p", "h2", "h3", "h4", "li"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        text = re.sub(r"\s+", " ", text)
        lines.append(text)
    return "\n\n".join(lines).strip()


def _fetch_single_text(title: str) -> tuple[str, list[dict]]:
    page = _wikisource_fetch_page(title)
    if page is None:
        return "", []
    html, revid = page
    text = _extract_prose(html)
    return text, ([{"title": title, "revid": revid}] if text else [])


def _direct_children(title: str, all_pages: list[str]) -> list[str]:
    """Return subpages of ``title`` that are direct children only."""
    prefix = title + "/"
    prefix_len = len(prefix)
    children: list[str] = []
    for t in all_pages:
        if not t.startswith(prefix):
            continue
        tail = t[prefix_len:]
        if "/" in tail:
            continue
        children.append(t)
    return children


def download_wikisource_work(
    title: str, visited: set[str] | None = None
) -> tuple[str, list[dict]]:
    """Return the concatenated prose text of a Wikisource work and the pages it came from.

    Recursively walks the subpage tree: for each node, enumerates direct
    children, and uses child text instead of the node's own text if the
    children provide more content (which is the common case for multi-chapter
    works). Pages are ``{"title", "revid"}`` records in text order.
    """
    if visited is None:
        visited = set()
    if title in visited:
        return "", []
    visited.add(title)

    try:
        own_text, own_pages = _fetch_single_text(title)
    except Exception as exc:
        log.warning("wikisource: failed to fetch %s: %s", title, exc)
        own_text, own_pages = "", []

    try:
        all_pages = _wikisource_list_subpages(title)
    except Exception as exc:
        log.warning("wikisource: failed to list subpages of %s: %s", title, exc)
        all_pages = []

    direct = _direct_children(title, all_pages)
    if not direct:
        return own_text, own_pages

    parts: list[str] = []
    child_pages: list[dict] = []
    for child in direct:
        child_text, pages = download_wikisource_work(child, visited)
        if child_text:
            parts.append(child_text)
            child_pages.extend(pages)
        time.sleep(WIKISOURCE_DELAY)

    children_text = "\n\n".join(parts).strip()
    # Prefer whichever has more text; usually children dominate for TOC pages
    # but for single-page works the main page may have more content than
    # accidentally-named subpages.
    if len(children_text.split()) >= len(own_text.split()):
        return children_text, child_pages
    return own_text, own_pages


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _wordcount(text: str) -> int:
    return len(text.split())


def _download_one_english(author: str, book: dict, out_dir: Path) -> dict | None:
    """Download one book; return its provenance record, or None if skipped or failed."""
    out_file = out_dir / author / f"{book['name']}.txt"
    if out_file.exists() and out_file.stat().st_size > 0:
        return None
    out_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        text, info = download_gutenberg(book["id"])
    except Exception as exc:
        log.error("failed en/%s/%s: %s", author, book["name"], exc)
        return None
    if _wordcount(text) < 1000:
        log.warning("short text en/%s/%s (%d words)", author, book["name"], _wordcount(text))
    out_file.write_text(text, encoding="utf-8")
    log.info("saved en/%s/%s (%d words)", author, book["name"], _wordcount(text))
    return {"status": "downloaded", "checked_at": utc_timestamp(), **info}


def _download_one_ukrainian(author: str, book: dict, out_dir: Path) -> dict | None:
    """Download one work; return its provenance record, or None if skipped or failed."""
    out_file = out_dir / author / f"{book['name']}.txt"
    if out_file.exists() and out_file.stat().st_size > 0:
        return None
    out_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        text, pages = download_wikisource_work(book["title"])
    except Exception as exc:
        log.error("failed uk/%s/%s: %s", author, book["name"], exc)
        return None
    if _wordcount(text) < 500:
        log.warning("short text uk/%s/%s (%d words)", author, book["name"], _wordcount(text))
        if not text:
            return None
    out_file.write_text(text, encoding="utf-8")
    log.info("saved uk/%s/%s (%d words)", author, book["name"], _wordcount(text))
    return {"status": "downloaded", "checked_at": utc_timestamp(), "pages": pages}


def corpus_stats(root: Path) -> dict[str, int]:
    """Words per author in ``root``."""
    stats: dict[str, int] = {}
    if not root.exists():
        return stats
    for author_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        total = 0
        for f in author_dir.glob("*.txt"):
            total += _wordcount(f.read_text(encoding="utf-8", errors="replace"))
        stats[author_dir.name] = total
    return stats


def download_english(authors: Iterable[str] | None = None) -> dict[str, dict]:
    """Download missing books; return provenance records keyed by relative path."""
    EN_DIR.mkdir(exist_ok=True)
    targets = list(ENGLISH.keys()) if authors is None else list(authors)
    provenance: dict[str, dict] = {}
    for author in targets:
        for book in tqdm(ENGLISH[author], desc=f"en/{author}"):
            record = _download_one_english(author, book, EN_DIR)
            if record is not None:
                provenance[relpath(EN_DIR / author / f"{book['name']}.txt")] = record
                time.sleep(0.5)
    return provenance


def download_ukrainian(authors: Iterable[str] | None = None) -> dict[str, dict]:
    """Download missing works; return provenance records keyed by relative path."""
    UK_DIR.mkdir(exist_ok=True)
    targets = list(UKRAINIAN.keys()) if authors is None else list(authors)
    provenance: dict[str, dict] = {}
    for author in targets:
        for book in tqdm(UKRAINIAN[author], desc=f"uk/{author}"):
            record = _download_one_ukrainian(author, book, UK_DIR)
            if record is not None:
                provenance[relpath(UK_DIR / author / f"{book['name']}.txt")] = record
                time.sleep(WIKISOURCE_DELAY)
    return provenance


def verify_sources(manifest: dict, langs: tuple[str, ...]) -> dict[str, dict]:
    """Re-fetch each local book and record whether the source still yields the same text.

    Local files are never overwritten. For Wikisource works whose text no
    longer matches, each page also gets ``revid_at_download``: the revision
    that was current when the file was downloaded. If it equals ``revid`` the
    page itself was not edited and only the rendering changed.
    """
    downloaded_at = {b["path"]: b["downloaded_at"] for b in manifest["books"]}
    provenance: dict[str, dict] = {}
    for _lang, _author, book, path in book_entries(langs):
        if not path.exists():
            continue
        rel = relpath(path)
        try:
            if book["source"] == "gutenberg":
                text, details = download_gutenberg(book["id"])
                time.sleep(0.5)
            else:
                text, pages = download_wikisource_work(book["title"])
                details = {"pages": pages}
                time.sleep(WIKISOURCE_DELAY)
        except Exception as exc:
            log.error("verify %s: %s", rel, exc)
            continue

        matches = hashlib.sha256(text.encode("utf-8")).hexdigest() == file_sha256(path)
        record = {
            "status": "matches_source" if matches else "source_changed",
            "checked_at": utc_timestamp(),
            **details,
        }
        if not matches:
            record["source_words"] = _wordcount(text)
            if book["source"] == "wikisource_uk" and rel in downloaded_at:
                for page in record["pages"]:
                    page["revid_at_download"] = _wikisource_revid_at(page["title"], downloaded_at[rel])
                    time.sleep(WIKISOURCE_DELAY)
        provenance[rel] = record
        log.info("verify %s: %s", rel, record["status"])
    return provenance
