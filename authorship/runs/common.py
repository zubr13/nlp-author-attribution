"""What every run on the cached features shares: the data of one length, and its settings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from authorship.cache import cached_features
from authorship.corpus import Corpus
from authorship.evaluation import feature_matrix
from authorship.extractors.base import ExtractorSpec
from authorship.extractors.registry import EXTRACTORS
from authorship.models import METHODS
from authorship.preprocessing import textnorm
from authorship.preprocessing.chunks import MAX_SAMPLES_PER_AUTHOR, Sample, build_samples
from authorship.seed import RANDOM_SEED
from authorship.splits import load_or_build_split


def chunks(corpus: Corpus, length: int, normalize: bool = False) -> tuple[list[Sample], list[Sample]]:
    """The chunks of ``length`` words, and what the models see of them.

    With ``normalize`` the second list holds the normalized texts of the same
    windows; splits and predictions identify each chunk by its raw text.
    """
    raw = build_samples(corpus.root, corpus.authors, length)
    return raw, (build_samples(corpus.root, corpus.authors, length, normalize=True) if normalize else raw)


@dataclass(frozen=True)
class LengthData:
    samples: list[Sample]  # raw chunks, the keys of the split
    inputs: list[Sample]  # the texts the features were extracted from
    features: pd.DataFrame  # cached vectors of ``inputs``, with author and book
    split: dict


def length_data(
    corpus: Corpus,
    mode: str,
    length: int,
    spec: ExtractorSpec,
    corpus_version: str,
    normalize: bool = False,
    samples: tuple[list[Sample], list[Sample]] | None = None,
) -> LengthData:
    """Chunks, cached features and saved split of one length; ``samples`` reuses :func:`chunks`."""
    raw, inputs = samples or chunks(corpus, length, normalize)
    features = cached_features(spec, inputs)
    split = load_or_build_split(mode, corpus.lang, length, raw, corpus.root, corpus_version)
    return LengthData(raw, inputs, features, split)


def extra_specs(methods: Iterable[str], lang: str, parse: str, normalize: bool) -> dict[str, ExtractorSpec]:
    """Specs of the extractors ``methods`` read besides the run's (``Method.extractors``), by name."""
    names = dict.fromkeys(e for m in methods for e in METHODS[m].extractors)
    return {name: EXTRACTORS[name].spec(lang, parse, normalize) for name in names}


def extra_inputs(specs: dict[str, ExtractorSpec], inputs: list[Sample]) -> dict[str, np.ndarray]:
    """Their cached vectors, rows aligned with ``inputs`` (for :func:`authorship.evaluation.model_inputs`)."""
    out = {}
    for name, spec in specs.items():
        out[name], _, valid = feature_matrix(cached_features(spec, inputs))
        if not valid.all():  # evaluate leaves out only the NaN rows of the run's own features
            raise ValueError(f"{spec.cache_dir.name} has NaN vectors")
    return out


def settings(lengths: list[int], normalize: bool = False) -> dict:
    """The ``settings`` of a run record shared by all scripts."""
    return {
        "lengths": list(lengths),
        "random_seed": RANDOM_SEED,
        "max_samples_per_author": MAX_SAMPLES_PER_AUTHOR,
        "normalization": textnorm.describe() if normalize else None,
    }
