"""The feature cache: vectors keyed by chunk text hash, one store per extractor version.

``results/features/<lang>/<extractor>-<version_id>/`` holds ``vectors.parquet``
(index ``text_sha256``), ``extractor.json`` (the spec's params) and
``schema.json`` (the features), shared by all lengths, modes and runs.
"""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd

from authorship.extractors.base import Extractor, ExtractorSpec
from authorship.preprocessing.chunks import Sample, text_key

SAVE_EVERY_S = 60

log = logging.getLogger(__name__)


def load_vector_store(spec: ExtractorSpec) -> pd.DataFrame:
    """Feature vectors indexed by ``text_sha256``; empty if nothing is cached yet."""
    path = spec.cache_dir / "vectors.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(
        columns=spec.feature_codes,
        index=pd.Index([], name="text_sha256"),
        dtype=np.float64,
    )


def save_vector_store(spec: ExtractorSpec, store: pd.DataFrame) -> None:
    d = spec.cache_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "extractor.json").write_text(
        json.dumps(spec.params, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (d / "schema.json").write_text(
        json.dumps(list(spec.schema), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp = d / "vectors.parquet.tmp"
    store.to_parquet(tmp)
    os.replace(tmp, d / "vectors.parquet")


def add_vectors(
    spec: ExtractorSpec, store: pd.DataFrame, keys: list[str], metrics: pd.DataFrame
) -> pd.DataFrame:
    """``store`` plus the extractor output ``metrics`` for the texts ``keys``."""
    feature_cols = [c for c in metrics.columns if c != "text"]
    if feature_cols != spec.feature_codes:
        raise RuntimeError(
            "the extractor returned a different metric set than its "
            "spec; the cache key would not describe these vectors"
        )
    new = metrics[feature_cols].apply(pd.to_numeric, errors="coerce")
    new.index = pd.Index(keys, name="text_sha256")
    return new if store.empty else pd.concat([store, new])


def fill(extractor: Extractor, samples: list[Sample], workers: int) -> None:
    """Extract every chunk missing from the store, in ``workers`` processes.

    Jobs go to whichever worker is free, and the store is saved at least
    every ``SAVE_EVERY_S`` seconds, so an interrupted run resumes where it
    stopped.
    """
    spec = extractor.spec
    store = load_vector_store(spec)
    jobs = extractor.jobs(samples, store)
    if not jobs:
        return
    n_missing = sum(len(keys) for keys, _, _ in jobs)
    log.info(
        "extracting %d feature vectors (%s/%s) with %d worker(s)",
        n_missing, spec.lang, spec.cache_dir.name, workers,
    )
    start = last_save = time.monotonic()
    done = 0

    def collect(keys: list[str], metrics: pd.DataFrame) -> None:
        nonlocal store, done, last_save
        store = add_vectors(spec, store, keys, metrics)
        done += len(keys)
        now = time.monotonic()
        if now - last_save >= SAVE_EVERY_S or done == n_missing:
            save_vector_store(spec, store)
            last_save = now
            rate = done / (now - start)
            log.info(
                "  %d/%d vectors, %.1f/s, about %.0f min left",
                done, n_missing, rate, (n_missing - done) / rate / 60,
            )

    initializer, initargs = extractor.initializer()
    if workers == 1:
        initializer(*initargs)
        for keys, fn, args in jobs:
            collect(keys, fn(*args))
        return

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=initargs,
    ) as pool:
        futures = {pool.submit(fn, *args): keys for keys, fn, args in jobs}
        for future in as_completed(futures):
            collect(futures[future], future.result())


def cached_features(spec: ExtractorSpec, samples: list[Sample]) -> pd.DataFrame:
    """Cached vectors, rows aligned with ``samples``, plus ``author`` and ``book`` (see :func:`fill`)."""
    store = load_vector_store(spec)
    keys = [text_key(s.text) for s in samples]
    n_missing = len(set(keys) - set(store.index))
    if n_missing:
        raise RuntimeError(
            f"{n_missing} of {len(keys)} chunks have no vectors in {spec.cache_dir}; "
            "run experiment.py with the same --parse / --normalize and lengths first"
        )
    log.info("cache hit: all %d vectors in %s/%s", len(keys), spec.lang, spec.cache_dir.name)
    df = store.loc[keys].reset_index(drop=True)
    df.insert(0, "author", [s.author for s in samples])
    df.insert(1, "book", [s.book for s in samples])
    return df
