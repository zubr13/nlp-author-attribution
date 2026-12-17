"""Fixtures: results folders in ``tmp_path`` and the tiny synthetic corpus."""

from __future__ import annotations

from pathlib import Path

import pytest
from synthetic import TINY_CORPUS, write_corpus

from authorship import paths, splits
from authorship.extractors import book_parse


@pytest.fixture
def results_dirs(tmp_path, monkeypatch):
    """Feature, parse and split folders under ``tmp_path``, never ``results/``."""
    root = tmp_path / "results"
    monkeypatch.setattr(paths, "FEATURES_DIR", root / "features")
    monkeypatch.setattr(paths, "PARSES_DIR", root / "parses")
    monkeypatch.setattr(paths, "SPLITS_DIR", root / "splits")
    yield root
    book_parse.book_text.cache_clear()
    splits.clear_caches()


@pytest.fixture
def tiny_corpus(tmp_path, results_dirs) -> tuple[Path, set[str]]:
    return write_corpus(tmp_path / "corpus", TINY_CORPUS), set(TINY_CORPUS)
