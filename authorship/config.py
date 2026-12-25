"""Experiment configs: one YAML file per experiment, validated with Pydantic.

``experiment.py``, ``baselines.py`` and ``feature_importance.py`` take
``--config FILE``. Every key of the file is the command-line option of the
same name (``exclude_features`` for ``--exclude-features``), plus ``script``,
the script the file is for. Options given on the command line override the
file, and the merged values are validated again, so both go through the same
checks. Example (``configs/experiment/uk_no_pos.yaml``)::

    script: experiment.py
    only: uk
    mode: cross_book
    exclude_features: [PartOfSpeech]
    tag: uk_no_pos

Missing keys take the defaults below. Design constants that the saved splits
and caches depend on stay in code: the random seed (``seed.py``), chunks per
author (``preprocessing/chunks.py``), folds and the overlap threshold
(``splits.py``) and the classifier settings (``models.py``); every run record
lists them under ``settings``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, TypeVar

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from authorship import paths
from authorship.extractors.book_parse import PARSE_SEGMENT_WORDS
from authorship.extractors.registry import DEFAULT_EXTRACTOR, EXTRACTORS
from authorship.extractors.stylometrix import PARSE_UNITS
from authorship.models import BASELINES, FUSIONS, HYBRIDS, MASKED, METHODS, READABLES, reads_features

# Application Security Requirement: config files are parsed with
# yaml.safe_load, capped in size, and validated against strict schemas
# (unknown keys rejected); --tag stays a single safe directory name.
MAX_CONFIG_BYTES = 64 * 1024
TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _default_lengths() -> tuple[int, ...]:
    """Step 50: 100-500, step 100: 500-1000, step 250: 1000-1500, then step 500: 1500-3000."""
    grid = [*range(100, 501, 50), *range(600, 1001, 100), *range(1250, 1501, 250), *range(2000, 3001, 500)]
    return tuple(grid)


DEFAULT_LENGTHS: tuple[int, ...] = _default_lengths()


def _registered(name: str) -> str:
    known = BASELINES + FUSIONS + HYBRIDS + READABLES + MASKED
    if name not in known:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(known)}")
    return name


def _extractor(name: str) -> str:
    if name not in EXTRACTORS:
        raise ValueError(f"unknown extractor {name!r}; choose from {', '.join(EXTRACTORS)}")
    return name


Method = Annotated[str, AfterValidator(_registered)]
ExtractorName = Annotated[str, AfterValidator(_extractor)]
Language = Literal["en", "uk"]
Mode = Literal["within_book", "cross_book"]
Length = Annotated[int, Field(ge=10, le=100_000)]
Tag = Annotated[str, Field(pattern=f"^{TAG_RE.pattern}$")]
FeatureName = Annotated[str, Field(pattern=r"^[A-Za-z0-9_]{1,64}$")]


class RunConfig(BaseModel):
    """Options shared by the scripts that train on the cached features."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    script_name: ClassVar[str]

    script: str
    only: Language | None = None
    lengths: list[Length] = Field(default_factory=lambda: list(DEFAULT_LENGTHS), min_length=1, max_length=200)
    parse: Literal["book", "chunk"] = "book"

    @field_validator("script")
    @classmethod
    def _script(cls, value: str) -> str:
        if value != cls.script_name:
            raise ValueError(f"this config is for {value}, not {cls.script_name}")
        return value

    @field_validator("lengths")
    @classmethod
    def _unique_lengths(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("lengths must not repeat")
        return value

    @property
    def languages(self) -> list[str]:
        return ["en", "uk"] if self.only is None else [self.only]


class ClassificationConfig(RunConfig):
    """Options of the classification pipeline (``runs/classification.py``)."""

    mode: Mode | Literal["both"]
    extractor: ExtractorName = DEFAULT_EXTRACTOR
    features: list[FeatureName] = Field(default_factory=list, max_length=500)
    exclude_features: list[FeatureName] = Field(default_factory=list, max_length=500)
    tag: Tag | None = None
    normalize: bool = False

    @model_validator(mode="after")
    def _selection_needs_tag(self) -> ClassificationConfig:
        if (self.features or self.exclude_features) and not self.tag:
            raise ValueError("features / exclude_features need tag to name the feature set")
        return self

    @model_validator(mode="after")
    def _extractor_has_languages(self) -> ClassificationConfig:
        known = EXTRACTORS[self.extractor].languages
        if unknown := [lang for lang in self.languages if lang not in known]:
            raise ValueError(f"the {self.extractor} extractor has no {', '.join(unknown)} model; use only: {known[0]}")
        return self


class ExperimentConfig(ClassificationConfig):
    script_name = "experiment.py"

    mode: Mode | Literal["both"] = "within_book"
    workers: int = Field(default=2, ge=1)
    device: Literal["auto", "cpu", "gpu"] = "auto"

    @field_validator("workers")
    @classmethod
    def _workers(cls, value: int) -> int:
        if value > (os.cpu_count() or 1):
            raise ValueError(f"use 1 to {os.cpu_count()} workers")
        return value


class BaselinesConfig(ClassificationConfig):
    script_name = "baselines.py"

    mode: Mode | Literal["both"] = "both"
    methods: list[Method] = Field(default_factory=lambda: list(BASELINES), min_length=1)

    @model_validator(mode="after")
    def _features_need_a_reader(self) -> BaselinesConfig:
        unread = [m for m in self.methods if not reads_features(METHODS[m])]
        if (self.features or self.exclude_features) and unread:
            raise ValueError(f"a feature selection does not change {', '.join(unread)}; name the methods to run")
        if self.extractor != DEFAULT_EXTRACTOR and unread:
            raise ValueError(f"the extractor does not change {', '.join(unread)}; name the methods to run")
        return self

    @model_validator(mode="after")
    def _extra_extractors(self) -> BaselinesConfig:
        if repeated := [m for m in self.methods if self.extractor in METHODS[m].extractors]:
            raise ValueError(f"{', '.join(repeated)} already reads the {self.extractor} vectors; leave extractor out")
        _check_extra_extractors(self.methods, self.languages)
        return self


class ImportanceConfig(RunConfig):
    script_name = "feature_importance.py"

    mode: Mode = "cross_book"
    method: Literal["random_forest"] | Method = "random_forest"

    @model_validator(mode="after")
    def _explainable(self) -> ImportanceConfig:
        method = METHODS[self.method]
        if self.method != "random_forest" and not (method.group in ("fusion", "hybrid") and reads_features(method)):
            raise ValueError(f"{self.method} is neither the Random Forest nor a fusion that reads StyloMetrix")
        _check_extra_extractors([self.method], self.languages)
        return self


class AuthorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Annotated[str, Field(min_length=1, max_length=100)]
    site: Literal["zbruc.eu", "tyzhden.ua"]
    archive: Annotated[str, Field(pattern=r"^[a-z0-9-]{1,64}$")]


class SetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    authors: list[Tag] = Field(min_length=2, max_length=50)
    chunks_per_author: int = Field(ge=2, le=1000)


class UnseenConfig(BaseModel):
    """Options of ``authorship unseen`` (``runs/unseen.py``): the authors, the two periods and the runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: Literal["unseen"]
    authors: dict[Tag, AuthorConfig] = Field(min_length=2, max_length=50)
    published_after: date
    read_until: date
    read_since: date
    sets: dict[Tag, SetConfig] = Field(min_length=1, max_length=10)
    lengths: list[Length] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def _consistent(self) -> UnseenConfig:
        if not self.read_since < self.read_until < self.published_after:
            raise ValueError("the dates must be in the order read_since, read_until, published_after")
        for name, group in self.sets.items():
            if unknown := [a for a in group.authors if a not in self.authors]:
                raise ValueError(f"set {name}: unknown author {', '.join(unknown)}")
        return self


class TopicsConfig(BaseModel):
    """Options of ``authorship topics`` (``runs/topics.py``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: Literal["topics"]
    lengths: list[Length] = Field(min_length=1, max_length=50)
    pool: int = Field(ge=6, le=1000)  # texts drawn per author; a third of them is the training set
    likeness: Literal["words", "neural"] = "words"  # what makes two texts alike in topic; also the results folder
    methods: list[Tag] = Field(default_factory=list, max_length=50)  # of runs/topics.py; empty: all
    topics: dict[Tag, str] = Field(default_factory=dict, max_length=20)  # words separated by spaces, for `count`

    @field_validator("pool")
    @classmethod
    def _thirds(cls, value: int) -> int:
        if value % 3:
            raise ValueError("pool must be a multiple of 3")
        return value


def _check_extra_extractors(methods: list[str], languages: list[str]) -> None:
    for method in methods:
        if any(lang not in METHODS[method].languages for lang in languages):
            raise ValueError(f"{method} works for one language; use only: {METHODS[method].languages[0]}")
    for method, name in ((m, e) for m in methods for e in METHODS[m].extractors):
        known = EXTRACTORS[name].languages
        if any(lang not in known for lang in languages):
            raise ValueError(f"{method} reads the {name} vectors; use only: {known[0]}")


def _errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg'].removeprefix('Value error, ')}" for e in exc.errors()
    )


ConfigModel = TypeVar("ConfigModel", bound=BaseModel)


def load_config(path: Path, model: type[ConfigModel]) -> tuple[ConfigModel, dict]:
    """The validated config in ``path`` and a record of the file (path, sha256)."""
    if not path.is_file():
        raise ValueError(f"{path}: config file not found")
    raw = path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError(f"{path}: config files are limited to {MAX_CONFIG_BYTES // 1024} KB")
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: not valid UTF-8 YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a config is a mapping of option names to values")
    try:
        config = model.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"{path}: {_errors(exc)}") from exc
    return config, {"path": paths.shown(path), "sha256": hashlib.sha256(raw, usedforsecurity=False).hexdigest()}


def tag(value: str) -> str:
    """argparse type of output names (``--name`` of ``stats.py friedman``)."""
    if not TAG_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "use 1-64 letters, digits, '_', '-' or '.', starting with a letter or digit"
        )
    return value


def add_parse_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--parse",
        choices=PARSE_UNITS,
        help="book: parse each book once, in segments of about "
        f"{PARSE_SEGMENT_WORDS} words, and cut every chunk out of that parse (default); "
        "chunk: parse every chunk on its own (the extractor of the results before 2026-10-31)",
    )


def add_extractor_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--extractor",
        choices=list(EXTRACTORS),
        help="the features: stylometrix (default), or neural, the mean-pooled embeddings of a pretrained encoder "
        "(Ukrainian only), with results in results/neural/",
    )


def add_selection_arguments(p: argparse.ArgumentParser, out: str) -> None:
    """``--features``, ``--exclude-features`` and ``--tag``; ``out`` is where a tagged run writes."""
    p.add_argument(
        "--features",
        nargs="+",
        metavar="NAME",
        help="use only these StyloMetrix groups (e.g. Lexical Grammar) or feature codes",
    )
    p.add_argument(
        "--exclude-features",
        nargs="+",
        metavar="NAME",
        help="drop these StyloMetrix groups or feature codes",
    )
    p.add_argument(
        "--tag",
        help=f"name of the feature set; results go to {out} (required with --features / --exclude-features)",
    )


def add_mlflow_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mlflow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="log every run record to MLflow in results/mlflow/ (default; see track.py)",
    )


def parse_args(
    p: argparse.ArgumentParser, model: type[RunConfig], argv: list[str] | None
) -> tuple[argparse.Namespace, dict]:
    """Parse ``argv`` on top of ``--config``; returns the arguments (config
    fields validated by ``model``) and the ``config`` section of the run record.

    Defaults come from ``model``, so the parser's own options need none.
    """
    p.set_defaults(**{
        name: field.get_default(call_default_factory=True)
        for name, field in model.model_fields.items()
        if name != "script"
    })
    p.add_argument(
        "--config",
        type=Path,
        metavar="YAML",
        help="experiment config (see configs/); options given on the command line override it",
    )
    known, _ = p.parse_known_args(argv)
    source = None
    if known.config is not None:
        try:
            config, source = load_config(known.config, model)
        except ValueError as exc:
            p.error(str(exc))
        p.set_defaults(**config.model_dump(exclude={"script"}))
    args = p.parse_args(argv)
    values: dict[str, Any] = {k: getattr(args, k) for k in model.model_fields if k != "script"}
    try:
        config = model.model_validate(values | {"script": model.script_name})
    except ValidationError as exc:
        p.error(_errors(exc))
    vars(args).update(config.model_dump(exclude={"script"}))
    return args, {"source": source, "values": config.model_dump()}
