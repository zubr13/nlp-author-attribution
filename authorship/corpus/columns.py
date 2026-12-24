"""Columns of living authors, collected from the sites that publish them (``authorship unseen collect``).

Two periods per author: ``unseen`` texts, published after the neural model
was, and ``read`` texts, whose page is listed in the model's own training
corpus (:mod:`authorship.corpus.kobza`). Both have the same number of texts
per author, the newest ones of each period.

The texts are under copyright, so they stay in ``columns_dataset/`` (not in
git); ``columns_manifest.json`` lists the link, date and checksum of each.

Application Security Requirement: only the allow-listed sites are fetched,
over HTTPS, with a size cap and timeout, and at the pace their robots.txt
asks for. File names are built from numeric page ids only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Container
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

from authorship import paths
from authorship.corpus import kobza
from authorship.corpus.download import MAX_RESPONSE_BYTES, REQUEST_TIMEOUT, USER_AGENT
from authorship.corpus.manifest import corpus_version

PERIODS = ("read", "unseen")
MONTHS = ("січня", "лютого", "березня", "квітня", "травня", "червня", "липня", "серпня", "вересня", "жовтня",
          "листопада", "грудня")
# The two magazines set these differently, which would give an author away.
TYPOGRAPHY = str.maketrans({**dict.fromkeys("’‘ʼ‛`", "'"), **dict.fromkeys("„“”‟", '"'), **dict.fromkeys("–‒―", "—"),
                            "«": '"', "»": '"', "\u00a0": " ", "\u00ad": None, "\u200b": None, "\u0301": None})
RUSSIAN = re.compile(r"[ыэъё]", re.IGNORECASE)
INTERVIEWER = re.compile(r"\b(розмовля|спілкува|підготу|записа|підготовк|розпитува)", re.IGNORECASE)
SPEAKER = re.compile(r"[А-ЯІЇЄҐ]\. ?[А-ЯІЇЄҐ]\.:")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Author:
    name: str  # as the site prints it
    site: str
    archive: str  # the site's id of the author's archive


@dataclass(frozen=True)
class Page:
    """One entry of an author's archive."""

    author: str
    id: str
    url: str
    title: str
    published: str  # ISO date


@dataclass(frozen=True)
class Site:
    delay: float  # seconds between requests
    archive_url: Callable[[str, int], str]  # of (archive, page number from 0)
    entries: Callable[[BeautifulSoup, str, str], list[Page]]  # of (archive page, author key, author name)
    body: Callable[[BeautifulSoup], Tag | None]


def _text(tag: Tag | None) -> str:
    return " ".join(tag.get_text(" ").split()) if tag else ""


def _zbruc_entries(soup: BeautifulSoup, author: str, name: str) -> list[Page]:
    pages = []
    for item in soup.select(".post-item"):
        link, day = item.find("a", href=re.compile(r"/node/\d+$")), item.select_one('[property="dc:date"]')
        if link is None or day is None or _text(item.select_one(".item-author")) != name:
            continue
        node = str(link["href"]).rsplit("/", 1)[1]
        pages.append(Page(author, node, f"https://zbruc.eu/node/{node}", _text(item.select_one(".item-title")),
                          str(day["content"])[:10]))
    return pages


def _tyzhden_entries(soup: BeautifulSoup, author: str, name: str) -> list[Page]:
    pages = []
    for item in soup.select("div.news-item"):
        link, post = item.find("a", href=True), re.search(r"post(\d+)", " ".join(item.get("class") or []))
        day = _text(item.select_one("time")).replace(",", "").split()
        if link is None or post is None or len(day) != 3 or _text(item.select_one(".auth")) != name:
            continue  # texts written with somebody else have two names
        published = date(int(day[2]), MONTHS.index(day[1].lower()) + 1, int(day[0]))
        pages.append(Page(author, post[1], str(link["href"]), _text(item.select_one("h3")), published.isoformat()))
    return pages


SITES: dict[str, Site] = {
    "zbruc.eu": Site(
        10.0,  # Crawl-delay in its robots.txt
        lambda archive, page: f"https://zbruc.eu/taxonomy/term/{archive}?page={page}",
        _zbruc_entries,
        lambda soup: soup.select_one(".single-text .text"),
    ),
    "tyzhden.ua": Site(
        2.0,
        lambda archive, page: f"https://tyzhden.ua/person/{archive}/page/{page + 1}/",
        _tyzhden_entries,
        lambda soup: soup.select_one("article .entry-content"),
    ),
}


def fetch(url: str, site: str, cached: Path) -> BeautifulSoup:
    """The page at ``url``, from ``cached`` if it was fetched before."""
    if not cached.is_file():
        if not url.startswith(f"https://{site}/") or site not in SITES:
            raise ValueError(f"refused to fetch {url!r}")
        with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT, stream=True) as r:
            r.raise_for_status()
            data = r.raw.read(MAX_RESPONSE_BYTES + 1, decode_content=True)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError(f"response too large for {url!r}")
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
        time.sleep(SITES[site].delay)
    return BeautifulSoup(cached.read_bytes(), "html.parser")


def archive(author: str, who: Author, since: str, enough: Callable[[list[Page]], bool], raw: Path) -> list[Page]:
    """The author's texts, newest first, back to the ISO date ``since`` or until there are ``enough``."""
    site = SITES[who.site]
    pages: dict[str, Page] = {}
    for number in range(200):
        soup = fetch(site.archive_url(who.archive, number), who.site, raw / who.site / f"{author}-{number}.html")
        new = {p.id: p for p in site.entries(soup, author, who.name) if p.id not in pages}
        pages |= new
        if not new or min(p.published for p in new.values()) < since or enough(list(pages.values())):
            break
    return sorted((p for p in pages.values() if p.published >= since), key=lambda p: (p.published, p.id), reverse=True)


def _is_quotation(p: Tag, text: str) -> bool:
    """Verse, a paragraph quoted whole, or Russian: somebody else's words."""
    verse = len(p.find_all("br")) >= 3
    whole = text.startswith('"') and text.endswith('"') and text.count('"') == 2 and len(text.split()) >= 15
    return verse or whole or len(RUSSIAN.findall(text)) >= 3


def _is_set_in(p: Tag, *tags: str) -> bool:
    """The whole paragraph is inside these tags, such as an editor's note or an epigraph in italics."""
    strings = [s for s in p.find_all(string=True) if s.strip()]
    return bool(strings) and all(s.find_parent(tags) for s in strings)


def is_conversation(body: Tag) -> bool:
    """An interview or a transcribed talk: a credit names who held or wrote it, or speakers are labelled."""
    texts = [(p, " ".join(p.get_text("").split())) for p in body.find_all("p")]
    credited = any(len(t.split()) < 25 and INTERVIEWER.search(t) and _is_set_in(p, "em", "i", "strong", "b") for p, t in texts)
    return credited or sum(bool(SPEAKER.match(t)) for _, t in texts) >= 3


def _is_caption(text: str) -> bool:
    """A short line that does not end as a sentence: a heading, a signature, or a credit that may name the author."""
    return len(text.split()) < 15 and not text.rstrip('")').endswith((".", "!", "?", "…", ":", ";", ","))


def clean(body: Tag) -> str:
    """The author's own paragraphs, one per line, in one typography."""
    lines = []
    for p in body.find_all("p"):
        if p.find_parent(["blockquote", "figure", "table"]) or p.find("p"):
            continue
        text = " ".join(p.get_text(" " if p.find("br") else "").translate(TYPOGRAPHY).split())
        if text and not p.find("img") and not _is_set_in(p, "em", "i") and not _is_quotation(p, text) and not _is_caption(text):
            lines.append(text)
    return "\n".join(lines) + "\n"


def select(pages: list[Page], in_corpus: Container[str], after: str, until: str, most: int) -> dict[str, list[Page]]:
    """The newest texts of each period of one author, as many in one as in the other, at most ``most``.

    ``in_corpus`` holds the pages the model has read, by :func:`authorship.corpus.kobza.key`. A title that
    comes back in both periods is taken for a reprint and left out.
    """
    unseen = [p for p in pages if p.published > after]
    read = [p for p in pages if p.published <= until and kobza.key(p.url) in in_corpus]
    both = {p.title.lower() for p in unseen} & {p.title.lower() for p in pages if p.published <= after}
    unseen, read = ([p for p in part if p.title.lower() not in both] for part in (unseen, read))
    n = min(len(unseen), len(read), most)
    return {"read": read[:n], "unseen": unseen[:n]}


def save(period: str, who: Author, page: Page, seen: dict | None, raw: Path, root: Path) -> dict | None:
    """Fetch, clean and write one text; its manifest entry, or None if nothing is left of it."""
    soup = fetch(page.url, who.site, raw / who.site / f"{page.id}.html")
    body = SITES[who.site].body(soup)
    if body and is_conversation(body):
        log.info("%s: left out, a conversation with other people", page.url)
        return None
    text = clean(body) if body else ""
    if len(text.split()) < 50:
        log.warning("%s: no text left after cleaning", page.url)
        return None
    path = root / period / page.author / f"{page.id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {
        "path": f"{period}/{page.author}/{path.name}",
        "period": period,
        **asdict(page),
        "words": len(text.split()),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "in_training_corpus": seen,
    }


def remove_others(entries: list[dict], root: Path) -> None:
    """Delete the texts that are not in ``entries``: an earlier choice of authors or dates left them."""
    keep = {root / e["path"] for e in entries}
    for path in (p for period in PERIODS for p in (root / period).rglob("*.txt")):
        if path not in keep:
            path.unlink()


def load_manifest(path: Path | None = None) -> dict:
    return json.loads((path or paths.COLUMNS_MANIFEST).read_text(encoding="utf-8"))


def write_manifest(entries: list[dict], authors: dict[str, Author], path: Path | None = None) -> dict:
    entries = sorted(entries, key=lambda e: e["path"])
    manifest = {
        "corpus_version": corpus_version(entries),
        "authors": {key: asdict(who) for key, who in authors.items()},
        "texts": entries,
    }
    (path or paths.COLUMNS_MANIFEST).write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def check_texts(manifest: dict, root: Path) -> None:
    """Fail unless the texts on disk are those of the manifest."""
    for entry in manifest["texts"]:
        path = root / entry["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"{entry['path']} is missing or changed; run `authorship unseen collect`")
