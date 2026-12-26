"""Locations of the corpus, the caches and the results, all inside the project.

Modules read these at call time (``paths.SPLITS_DIR``, not a copy), so tests
can point every cache to a temporary folder.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EN_DIR = ROOT / "english_dataset"
UK_DIR = ROOT / "ukrainian_dataset"
CORPUS_MANIFEST = ROOT / "corpus_manifest.json"
COLUMNS_DIR = ROOT / "columns_dataset"  # under copyright, not in git
COLUMNS_MANIFEST = ROOT / "columns_manifest.json"
CONFIGS_DIR = ROOT / "configs"

RESULTS_DIR = ROOT / "results"
FEATURES_DIR = RESULTS_DIR / "features"
PARSES_DIR = RESULTS_DIR / "parses"
SPLITS_DIR = RESULTS_DIR / "splits"
FEATURE_SETS_DIR = RESULTS_DIR / "feature_sets"
NORMALIZED_DIR = RESULTS_DIR / "normalized"
IMPORTANCE_DIR = RESULTS_DIR / "importance"
STATS_DIR = RESULTS_DIR / "stats"
NORMALIZATION_DIR = RESULTS_DIR / "normalization"
UNSEEN_DIR = RESULTS_DIR / "unseen"
TOPICS_DIR = RESULTS_DIR / "topics"
EXPLAIN_DIR = RESULTS_DIR / "explain"
MLFLOW_DIR = RESULTS_DIR / "mlflow"


def shown(path: Path) -> str:
    """``path`` relative to the project, or just its name outside it, so records hold no user or host names."""
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved.name
