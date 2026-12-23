"""Every feature extractor, by the name ``--extractor`` takes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from authorship.extractors.base import Extractor, ExtractorSpec
from authorship.extractors.neural import ENCODERS, NeuralExtractor, neural_spec
from authorship.extractors.stylometrix import SPACY_MODELS, StyloMetrixExtractor, stylometrix_spec


@dataclass(frozen=True)
class Entry:
    spec: Callable[[str, str, bool], ExtractorSpec]  # of (language, --parse, --normalize)
    make: Callable[[Any, str], Extractor]  # of (that spec, --device)
    languages: tuple[str, ...]


EXTRACTORS: dict[str, Entry] = {
    "stylometrix": Entry(stylometrix_spec, StyloMetrixExtractor, tuple(SPACY_MODELS)),
    # a chunk's embedding depends on its text only, not on how books are parsed
    "neural": Entry(lambda lang, parse, normalize: neural_spec(lang), NeuralExtractor, tuple(ENCODERS)),
}
DEFAULT_EXTRACTOR = "stylometrix"
