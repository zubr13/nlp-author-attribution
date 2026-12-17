"""What every feature extractor provides: a spec (id, version, schema) and extraction jobs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from authorship import paths
from authorship.preprocessing.chunks import Sample


@dataclass(frozen=True)
class ExtractorSpec:
    """Everything besides the text itself that determines a feature vector.

    ``params`` holds the extractor id (``params["extractor"]``) and every
    setting the vectors depend on; their hash is the version id, and with it
    the cache folder. ``schema`` lists the features: ``code``, ``category``
    (feature group) and ``name_en``.
    """

    lang: str
    params: dict
    schema: tuple[dict, ...]

    @property
    def feature_codes(self) -> list[str]:
        return [f["code"] for f in self.schema]

    @property
    def version_id(self) -> str:
        blob = json.dumps(self.params, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob, usedforsecurity=False).hexdigest()[:12]

    @property
    def cache_dir(self) -> Path:
        return paths.FEATURES_DIR / self.lang / f"{self.params['extractor']}-{self.version_id}"

    def record(self) -> dict:
        """The ``extractors`` entry of a run record."""
        return {
            "version_id": self.version_id,
            "cache_dir": self.cache_dir.relative_to(paths.ROOT).as_posix(),
        } | self.params


# (text keys, function, arguments): the function returns one row of features per key.
Job = tuple[list[str], Callable[..., pd.DataFrame], tuple]


class Extractor(Protocol):
    """Computes the vectors of chunks that are missing from the cache.

    ``jobs`` splits the missing chunks into units of work. They run in worker
    processes prepared by ``initializer()`` (a function and its arguments),
    or in this process after calling it, so both must be module-level
    functions that can be pickled. Each job returns a frame with the
    columns of ``spec.schema``, one row per text key.
    """

    @property
    def spec(self) -> ExtractorSpec: ...

    def jobs(self, samples: list[Sample], store: pd.DataFrame) -> list[Job]: ...

    def initializer(self) -> tuple[Callable[..., None], tuple]: ...
