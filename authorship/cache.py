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
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd

from authorship.extractors.base import Extractor, ExtractorSpec
from authorship.preprocessing.chunks import Sample, text_key

SAVE_EVERY_S = 60
# Read by OpenMP (torch), OpenBLAS (numpy), MKL and Accelerate when a process loads them.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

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


def worker_threads(workers: int) -> dict[str, str]:
    """Thread limits of each of ``workers`` processes: an equal share of the CPUs.

    Unlimited, every worker starts one thread per CPU, and extraction on
    the CPU is several times slower. Variables already set are kept, and
    ``OMP_NUM_THREADS`` then also sets the others. One worker runs in this
    process and may use every CPU.
    """
    if workers == 1:
        return {}
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    share = os.environ.get("OMP_NUM_THREADS") or str(max(1, cpus // workers))
    return {name: os.environ.get(name) or share for name in THREAD_VARIABLES}


@contextmanager
def _environment(values: dict[str, str]) -> Iterator[None]:
    """``values`` in ``os.environ``, which spawned processes inherit, until the block ends."""
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def fill(extractor: Extractor, samples: list[Sample], workers: int) -> None:
    """Extract every chunk missing from the store, in ``workers`` processes.

    Jobs go to whichever worker is free, each worker is limited to its share
    of the CPUs (:func:`worker_threads`), and the store is saved at least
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

    with _environment(worker_threads(workers)), ProcessPoolExecutor(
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
