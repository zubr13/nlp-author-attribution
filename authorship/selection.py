"""Feature selection after the cache: StyloMetrix groups or single feature codes.

The cache always holds every feature, so an ablation or "only this group"
run needs no extraction.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from authorship.extractors.base import ExtractorSpec


def _expand_feature_names(spec: ExtractorSpec, names: tuple[str, ...]) -> set[str]:
    """Feature codes matching ``names``, each a feature group (category) or a feature code."""
    return {f["code"] for f in spec.schema if f["category"] in names or f["code"] in names}


def resolve_feature_selection(
    specs: Sequence[ExtractorSpec], include: tuple[str, ...], exclude: tuple[str, ...]
) -> dict[str, list[str]]:
    """Kept feature codes per language, in schema order.

    Every name must match a group or feature in at least one of the
    languages run, so typos fail loudly; a name that exists in only one
    language is simply ignored for the other.
    """
    for name in (*include, *exclude):
        if not any(_expand_feature_names(spec, (name,)) for spec in specs):
            available = "; ".join(
                f"{spec.lang}: {', '.join(sorted({f['category'] for f in spec.schema}))}"
                for spec in specs
            )
            raise ValueError(
                f"{name!r} is neither a feature group nor a feature code ({available})"
            )

    selected: dict[str, list[str]] = {}
    for spec in specs:
        keep = _expand_feature_names(spec, include) if include else set(spec.feature_codes)
        keep -= _expand_feature_names(spec, exclude)
        codes = [c for c in spec.feature_codes if c in keep]
        if not codes:
            raise ValueError(
                f"{spec.lang}: the feature selection leaves no features; "
                "choose groups that exist for this language or use --only"
            )
        selected[spec.lang] = codes
    return selected


def selection(
    specs: Sequence[ExtractorSpec], include: Sequence[str], exclude: Sequence[str]
) -> dict[str, list[str] | None]:
    """Kept feature codes per language, or None for each when nothing is selected."""
    if not include and not exclude:
        return {spec.lang: None for spec in specs}
    return {**resolve_feature_selection(specs, tuple(include), tuple(exclude))}


def select_features(df: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """``df`` from :func:`authorship.cache.cached_features` with only the features ``codes``."""
    return df[["author", "book", *codes]]


def feature_listing(specs: Sequence[ExtractorSpec]) -> str:
    """The feature groups and codes of each spec, for ``--list-features``."""
    lines = []
    for spec in specs:
        groups: dict[str, list[str]] = {}
        for f in spec.schema:
            groups.setdefault(f["category"], []).append(f["code"])
        lines.append(f"{spec.lang}: {len(spec.schema)} features")
        lines += [f"  {group} ({len(codes)}): {', '.join(codes)}" for group, codes in groups.items()]
    return "\n".join(lines)
