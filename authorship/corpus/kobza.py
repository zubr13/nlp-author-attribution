"""Which web pages are in Kobza, the corpus Modern-LiBERTa was trained on (Haltiuk and Smywiński-Pohl, 2025).

Kobza is 150 GB of Parquet, but its documents carry their url, and only the
metadata columns are read here (about 7 GB of transfer, 10 minutes). A listed
page was in the training corpus. A page that is not listed may still be there:
UberText and part of CulturaX have no url, and near-duplicates were removed.
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

DATASET = "Goader/kobza"
REVISION = "5ec24e168e06ed0e7e0ef70fd734f610ac9ebf93"
N_FILES = 95
COLUMNS = ["source", "subsource", "timestamp", "url"]
RETRIES = 6

log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request


def key(url: str) -> str:
    """``url`` without scheme, ``www.``, query, fragment and closing slash, so that copies of a page match."""
    return re.sub(r"^https?://(www\.|m\.|mobile\.)?", "", re.split(r"[?#]", url)[0]).rstrip("/")


def _scan(number: int, hosts: str, folder: Path) -> pd.DataFrame:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    done = folder / f"{number:03d}.parquet"
    if done.is_file():
        return pd.read_parquet(done)
    path = f"datasets/{DATASET}@{REVISION}/{number:03d}_ukr_corpus_00000.parquet"
    for attempt in range(RETRIES):
        try:
            with HfFileSystem().open(path, block_size=1 << 20, cache_type="none") as f:
                table = pq.ParquetFile(f).read(columns=COLUMNS, use_threads=False)
            break
        except OSError as exc:  # rate limits and dropped connections
            if attempt == RETRIES - 1:
                raise
            log.warning("%s: %s; trying again", path, type(exc).__name__)
            time.sleep(30)
    found = table.filter(pc.fill_null(pc.match_substring_regex(table["url"], hosts), False)).to_pandas()
    done.parent.mkdir(parents=True, exist_ok=True)
    found.to_parquet(done)
    log.info("Kobza file %d of %d: %d pages", number + 1, N_FILES, len(found))
    return found


def pages(hosts: list[str], folder: Path) -> dict[str, dict]:
    """The pages of ``hosts`` in Kobza: ``{key(url): {"source", "crawl", "timestamp"}}``, the oldest copy of each.

    What was found in each file is kept in ``folder``, one folder per list of hosts.
    """
    pattern = r"^https?://(www\.|m\.|mobile\.)?(" + "|".join(re.escape(h) for h in hosts) + ")/"
    with ThreadPoolExecutor(3) as pool:
        found = pd.concat(pool.map(lambda i: _scan(i, pattern, folder), range(N_FILES)))
    found = found.assign(key=found["url"].map(key)).sort_values(["key", "timestamp", "source"], kind="stable")
    first = found.drop_duplicates("key")
    return {
        k: {"source": s, "crawl": c, "timestamp": t}
        for k, s, c, t in zip(first["key"], first["source"], first["subsource"], first["timestamp"], strict=True)
    }
