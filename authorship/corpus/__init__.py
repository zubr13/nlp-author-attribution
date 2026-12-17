"""The corpora: the curated book list, the downloader and the corpus manifest."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from authorship import paths
from authorship.corpus.books import ENGLISH, UKRAINIAN


@dataclass(frozen=True)
class Corpus:
    """One language's books: ``root/<author>/<book>.txt``."""

    lang: str
    name: str  # file name of the per-language results, e.g. english.csv
    root: Path
    authors: frozenset[str]  # every one must have a folder in root

    def books(self) -> dict[str, list[str]]:
        """Book file stems per author found in ``root``."""
        return {
            author: sorted(f.stem for f in (self.root / author).glob("*.txt"))
            for author in sorted(self.authors)
            if (self.root / author).is_dir()
        }


CORPORA = {
    "en": Corpus("en", "english", paths.EN_DIR, frozenset(ENGLISH)),
    "uk": Corpus("uk", "ukrainian", paths.UK_DIR, frozenset(UKRAINIAN)),
}
