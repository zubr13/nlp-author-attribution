"""Curated public-domain source list for the 5+5 authors.

Each entry is a dict with one of two shapes:

- Project Gutenberg (English):
    {"name": "<slug>", "source": "gutenberg", "id": <int>, ...}
- Ukrainian Wikisource "content root" (a main page whose subpages contain the
  actual chapters, or a single long page):
    {"name": "<slug>", "source": "wikisource_uk", "title": "<full title>", ...}

Both shapes also carry metadata copied into ``corpus_manifest.json``:

- ``work``: human-readable title of the work (or volume, for collections).
- ``genre``: coarse class used for confound analysis, one of ``GENRES``.
  ``long_prose`` covers both novels and the Ukrainian *повість*;
  ``collection`` is a volume of several works.
- ``notes`` (optional): known problems with the text, e.g. wrong attribution
  or overlap with another file.

The downloader in ``download.py`` knows how to fetch each source; for
Wikisource it prefers subpages discovered via the MediaWiki ``allpages`` API
and falls back to the main page's text if the work is a single article.
"""

from __future__ import annotations

from urllib.parse import quote

GENRES = {"long_prose", "short_prose", "drama", "travelogue", "collection"}

ENGLISH: dict[str, list[dict]] = {
    "austen": [
        {"name": "pride_and_prejudice", "source": "gutenberg", "id": 1342,
         "work": "Pride and Prejudice", "genre": "long_prose"},
        {"name": "emma", "source": "gutenberg", "id": 158,
         "work": "Emma", "genre": "long_prose"},
        {"name": "sense_and_sensibility", "source": "gutenberg", "id": 161,
         "work": "Sense and Sensibility", "genre": "long_prose"},
        {"name": "mansfield_park", "source": "gutenberg", "id": 141,
         "work": "Mansfield Park", "genre": "long_prose"},
    ],
    "twain": [
        {"name": "tom_sawyer", "source": "gutenberg", "id": 74,
         "work": "The Adventures of Tom Sawyer", "genre": "long_prose"},
        {"name": "huckleberry_finn", "source": "gutenberg", "id": 76,
         "work": "Adventures of Huckleberry Finn", "genre": "long_prose"},
        {"name": "connecticut_yankee", "source": "gutenberg", "id": 86,
         "work": "A Connecticut Yankee in King Arthur's Court", "genre": "long_prose"},
        {"name": "prince_and_pauper", "source": "gutenberg", "id": 1837,
         "work": "The Prince and the Pauper", "genre": "long_prose"},
        {"name": "innocents_abroad", "source": "gutenberg", "id": 3176,
         "work": "The Innocents Abroad", "genre": "travelogue"},
    ],
    "dickens": [
        {"name": "tale_of_two_cities", "source": "gutenberg", "id": 98,
         "work": "A Tale of Two Cities", "genre": "long_prose"},
        {"name": "great_expectations", "source": "gutenberg", "id": 1400,
         "work": "Great Expectations", "genre": "long_prose"},
        {"name": "oliver_twist", "source": "gutenberg", "id": 730,
         "work": "Oliver Twist", "genre": "long_prose"},
        {"name": "david_copperfield", "source": "gutenberg", "id": 766,
         "work": "David Copperfield", "genre": "long_prose"},
    ],
    "doyle": [
        {"name": "adventures_sherlock_holmes", "source": "gutenberg", "id": 1661,
         "work": "The Adventures of Sherlock Holmes", "genre": "short_prose"},
        {"name": "memoirs_sherlock_holmes", "source": "gutenberg", "id": 834,
         "work": "The Memoirs of Sherlock Holmes", "genre": "short_prose"},
        {"name": "hound_of_baskervilles", "source": "gutenberg", "id": 2852,
         "work": "The Hound of the Baskervilles", "genre": "long_prose"},
        {"name": "sign_of_four", "source": "gutenberg", "id": 2097,
         "work": "The Sign of the Four", "genre": "long_prose"},
        {"name": "study_in_scarlet", "source": "gutenberg", "id": 244,
         "work": "A Study in Scarlet", "genre": "long_prose"},
    ],
    "wells": [
        {"name": "time_machine", "source": "gutenberg", "id": 35,
         "work": "The Time Machine", "genre": "long_prose"},
        {"name": "war_of_worlds", "source": "gutenberg", "id": 36,
         "work": "The War of the Worlds", "genre": "long_prose"},
        {"name": "invisible_man", "source": "gutenberg", "id": 5230,
         "work": "The Invisible Man", "genre": "long_prose"},
        {"name": "island_dr_moreau", "source": "gutenberg", "id": 159,
         "work": "The Island of Doctor Moreau", "genre": "long_prose"},
        {"name": "first_men_moon", "source": "gutenberg", "id": 1013,
         "work": "The First Men in the Moon", "genre": "long_prose"},
    ],
}

OVERLAP_NOTE = (
    "Shares stories with {other}: about {share} of this file's 8-word "
    "sequences also occur there, so cross-book test chunks can repeat "
    "training text."
)

# Ukrainian Wikisource "content roots". Each title points to either a single
# long content page or a root whose subpages (listed via `allpages` with that
# prefix) contain the text. Titles here were verified by probing the live API.
UKRAINIAN: dict[str, list[dict]] = {
    "franko": [
        {"name": "zakhar_berkut", "source": "wikisource_uk",
         "title": "Твори (Франко, 1956–1962)/13/Захар Беркут",
         "work": "Захар Беркут", "genre": "long_prose"},
        {"name": "perekhresni_stezhky", "source": "wikisource_uk",
         "title": "Перехресні стежки (19??)",
         "work": "Перехресні стежки", "genre": "long_prose"},
        {"name": "boryslav_smiyetsya", "source": "wikisource_uk",
         "title": "Борислав сміється (1922)",
         "work": "Борислав сміється", "genre": "long_prose"},
    ],
    "ukrainka": [
        {"name": "lisova_pisnya", "source": "wikisource_uk",
         "title": "Лісова пісня",
         "work": "Лісова пісня", "genre": "drama"},
        {"name": "boyarynya", "source": "wikisource_uk",
         "title": "Бояриня (1918)",
         "work": "Бояриня", "genre": "drama"},
        {"name": "taka_yiyi_dolya", "source": "wikisource_uk",
         "title": "Така її доля",
         "work": "Така її доля", "genre": "short_prose",
         "notes": "About 1.1k words; the text opens with the author's name and title."},
        {"name": "chashka", "source": "wikisource_uk",
         "title": "Чашка",
         "work": "Чашка", "genre": "short_prose",
         "notes": "About 1k words."},
        {"name": "v_katakombakh", "source": "wikisource_uk",
         "title": "В катакомбах (1918)",
         "work": "В катакомбах", "genre": "drama"},
    ],
    "nechui": [
        {"name": "khmary", "source": "wikisource_uk",
         "title": "Хмари (Іван Нечуй-Левицький)",
         "work": "Хмари", "genre": "long_prose"},
        {"name": "mykola_dzherya", "source": "wikisource_uk",
         "title": "Микола Джеря (1926)",
         "work": "Микола Джеря", "genre": "long_prose"},
        {"name": "dvi_moskovky", "source": "wikisource_uk",
         "title": "Дві московки",
         "work": "Дві московки", "genre": "long_prose"},
        {"name": "zaporozhtsi_1940", "source": "wikisource_uk",
         "title": "Запорожці (Нечуй-Левицький, 1940)",
         "work": "Запорожці", "genre": "short_prose",
         "notes": "Kraków 1940 edition; the file includes the edition's title "
                  "page and editorial preface."},
    ],
    "kotsyubynsky": [
        {"name": "tini_zabutykh_predkiv", "source": "wikisource_uk",
         "title": "Твори (Коцюбинський, 1955)/2/Тіні забутих предків",
         "work": "Тіні забутих предків", "genre": "long_prose"},
        {"name": "dorogoyu_tsinoyu", "source": "wikisource_uk",
         "title": "Твори (Коцюбинський, 1955)/1/Дорогою ціною",
         "work": "Дорогою ціною", "genre": "long_prose"},
        {"name": "intermezzo", "source": "wikisource_uk",
         "title": "Твори (Коцюбинський, 1955)/2/Intermezzo",
         "work": "Intermezzo", "genre": "short_prose"},
        {"name": "tsvit_yabluni", "source": "wikisource_uk",
         "title": "Твори (Коцюбинський, 1955)/1/Цвіт яблуні",
         "work": "Цвіт яблуні", "genre": "short_prose"},
        {"name": "smikh", "source": "wikisource_uk",
         "title": "Твори (Коцюбинський, 1955)/2/Сміх",
         "work": "Сміх", "genre": "short_prose"},
        {"name": "fata_morgana", "source": "wikisource_uk",
         "title": "Твори (Коцюбинський, 1955)/2/Fata Morgana",
         "work": "Fata Morgana", "genre": "long_prose"},
        {"name": "koni_ne_vynni", "source": "wikisource_uk",
         "title": "Коні не винні (19??)",
         "work": "Коні не винні", "genre": "short_prose",
         "notes": "Filed under Lesia Ukrainka until 2026-12-23 (corpus_version ce892d16d6669b10)."},
    ],
    "vynnychenko": [
        {"name": "vybrani_tvory_1927", "source": "wikisource_uk",
         "title": "Вибрані твори (Винниченко, 1927, ДВУ)",
         "work": "Вибрані твори (1927)", "genre": "collection",
         "notes": OVERLAP_NOTE.format(
             other="tvory_1929_3 and tvory_1930_1", share="3% and 12%")},
        {"name": "tvory_1929_3", "source": "wikisource_uk",
         "title": "Твори (Винниченко, 1929)/3",
         "work": "Твори, т. 3 (1929)", "genre": "collection",
         "notes": OVERLAP_NOTE.format(other="vybrani_tvory_1927", share="6%")},
        {"name": "tvory_1930_1", "source": "wikisource_uk",
         "title": "Твори (Винниченко, 1930)/1",
         "work": "Твори, т. 1 (1930)", "genre": "collection",
         "notes": OVERLAP_NOTE.format(other="vybrani_tvory_1927", share="9%")},
    ],
}


def gutenberg_url(book_id: int) -> str:
    """Return the canonical plain-text URL on Project Gutenberg."""
    return f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"


def gutenberg_page_url(book_id: int) -> str:
    """Human-readable landing page of a Project Gutenberg eBook."""
    return f"https://www.gutenberg.org/ebooks/{book_id}"


def wikisource_page_url(title: str) -> str:
    """Human-readable Wikisource URL of ``title``."""
    return "https://uk.wikisource.org/wiki/" + quote(title.replace(" ", "_"))


def wikisource_api_url(title: str) -> str:
    """MediaWiki parse API URL that returns rendered HTML and revision id for ``title``."""
    return (
        "https://uk.wikisource.org/w/api.php?action=parse"
        f"&page={quote(title)}&format=json&prop=text%7Crevid&formatversion=2"
    )


def wikisource_subpages_url(prefix: str) -> str:
    """MediaWiki list=allpages URL that enumerates subpages of ``prefix``."""
    return (
        "https://uk.wikisource.org/w/api.php?action=query"
        "&list=allpages&apnamespace=0"
        f"&apprefix={quote(prefix + '/')}"
        "&aplimit=500&format=json&formatversion=2"
    )


def wikisource_revision_at_url(title: str, timestamp: str) -> str:
    """MediaWiki query URL for the latest revision of ``title`` at ``timestamp`` (ISO 8601)."""
    return (
        "https://uk.wikisource.org/w/api.php?action=query&prop=revisions"
        f"&titles={quote(title)}&rvlimit=1&rvdir=older&rvstart={quote(timestamp)}"
        "&rvprop=ids%7Ctimestamp&format=json&formatversion=2"
    )
