"""The random seed of every run, and seeds derived from it."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np

RANDOM_SEED = 42


def stable_seed(*parts) -> int:
    """Reproducible 31-bit int seed (hash() is not stable across all setups)."""
    s = b"|".join(repr(p).encode("utf-8") for p in parts)
    h = int(hashlib.sha256(s, usedforsecurity=False).hexdigest()[:8], 16) % 2**31
    return int(h) or 1


def seed_everything() -> None:
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    os.environ.setdefault("PYTHONHASHSEED", str(RANDOM_SEED))
