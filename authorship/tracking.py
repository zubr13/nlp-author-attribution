"""MLflow as an index over the run records in ``results/``.

Every ``run_*.json`` record (see :mod:`authorship.run_record`) becomes one
MLflow run: its settings as parameters, its scores as metrics (the text
length is the step, so MLflow charts accuracy by length), git and the record
itself as tags, and the record with its output files as artifacts. The files
in ``results/`` stay the source of truth; the database in
``results/mlflow/`` can be deleted and rebuilt with ``python track.py sync``.

:func:`describe` reads a record without MLflow; :func:`log_record` and
:func:`sync` write to MLflow.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from authorship import paths, run_record

log = logging.getLogger(__name__)

# Application Security Requirement: MLflow telemetry and agent hints are off
# before mlflow is first imported (MLflow reads them at import, and only this
# module imports mlflow), so no run data leaves the machine; the UI binds to
# 127.0.0.1 only; artifacts are only files listed in a record, inside the
# record's folder.
MLFLOW_ENV = {"MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true", "MLFLOW_DISABLE_AGENT_HINT": "1"}
os.environ.update(MLFLOW_ENV)
UI_HOST = "127.0.0.1"

EXPERIMENTS = {
    "experiment.py": "classification",
    "baselines.py": "classification",
    "feature_importance.py": "feature_importance",
    "stats.py": "stats",
    "textnorm.py": "textnorm",
}
DEFAULT_METHOD = {"experiment.py": "random_forest"}
PARAM_SECTIONS = ("corpus", "extractors", "feature_set", "settings", "split_params", "extraction", "normalization")
MAX_PARAM_LENGTH = 6000
MAX_KEY_LENGTH = 250
BATCH = 100
_KEY_CHARS = re.compile(r"[^A-Za-z0-9_\-. /]")


@dataclass
class RunContent:
    """What :func:`log_record` sends to MLflow for one record."""

    experiment: str
    run_name: str
    start_ms: int | None
    end_ms: int | None
    params: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    metrics: list[tuple[str, float, int]] = field(default_factory=list)  # key, value, step
    artifacts: list[Path] = field(default_factory=list)


def tracking_uri() -> str:
    return f"sqlite:///{(paths.MLFLOW_DIR / 'mlflow.db').as_posix()}"


def artifact_root(experiment: str) -> str:
    return (paths.MLFLOW_DIR / "artifacts" / experiment).as_uri()


# ---------------------------------------------------------------------------
# Record -> run content (no MLflow)
# ---------------------------------------------------------------------------


def _key(key: str) -> str:
    return _KEY_CHARS.sub("_", key)[:MAX_KEY_LENGTH]


def _text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= MAX_PARAM_LENGTH else text[: MAX_PARAM_LENGTH - 1] + "…"


def flatten(value: Any, prefix: str) -> Iterator[tuple[str, Any]]:
    """Dotted keys of every leaf; lists of plain values stay one leaf."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from flatten(v, f"{prefix}.{k}")
    elif isinstance(value, list) and any(isinstance(v, dict | list) for v in value):
        for i, v in enumerate(value):
            yield from flatten(v, f"{prefix}.{i}")
    else:
        yield prefix, value


def _ms(stamp: str | None) -> int | None:
    if not stamp:
        return None
    return int(datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp() * 1000)


def _params(record: dict) -> dict[str, str]:
    script = record.get("script", "")
    params: dict[str, Any] = {"script": script}
    for name in ("mode", "language", "command"):
        if record.get(name) is not None:
            params[name] = record[name]
    method = record.get("method", DEFAULT_METHOD.get(script))
    if method:
        params["method"] = method
    if EXPERIMENTS.get(script) == "classification":
        settings = record.get("settings") or {}
        params["normalize"] = settings.get("normalization") is not None
        params["feature_set"] = (record.get("feature_set") or {}).get("tag") or "all"
    for section in PARAM_SECTIONS:
        if record.get(section) is not None:
            params |= dict(flatten(record[section], section))
    config = record.get("config") or {}
    if config.get("source"):
        params["config.path"] = config["source"]["path"]
    params |= dict(flatten(config.get("values") or {}, "config"))
    params.pop("config.script", None)
    for item in record.get("inputs") or []:
        params[f"input.{item['label']}"] = item["path"]
    return {_key(k): _text(v) for k, v in params.items() if v is not None}


def _tags(record: dict, path: Path, sha256: str) -> dict[str, str]:
    git = record.get("git") or {}
    tags = {
        "record_path": paths.shown(path),
        "record_sha256": sha256,
        "script": record.get("script", ""),
        "argv": " ".join(record.get("argv") or []),
        "python": record.get("python", ""),
        "platform": record.get("platform", ""),
        "git.dirty": str(git.get("dirty", "")),
        "mlflow.source.name": record.get("script", ""),
        "mlflow.source.type": "LOCAL",
    }
    if git.get("commit"):
        tags["mlflow.source.git.commit"] = git["commit"]
    if git.get("diff_sha256"):
        tags["git.diff_sha256"] = git["diff_sha256"]
    return {k: v for k, v in tags.items() if v}


Metrics = list[tuple[str, float, int]]


def _scores(df: pd.DataFrame) -> Metrics:
    """``all_results*.csv``: accuracy, its spread and macro-F1 per language, by length."""
    out: Metrics = []
    for lang, g in df.groupby("language"):
        by_length = g.groupby("length")
        acc = by_length["accuracy"].agg(["mean", "std"]).fillna({"std": 0.0})
        f1 = by_length["macro_f1"].mean() if "macro_f1" in g else None
        for length, row in acc.iterrows():
            out += [(f"{lang}/accuracy", row["mean"], int(length)), (f"{lang}/accuracy_std", row["std"], int(length))]
            if f1 is not None:
                out.append((f"{lang}/macro_f1", f1[length], int(length)))
        out.append((f"{lang}/mean_accuracy", float(acc["mean"].mean()), 0))
        if f1 is not None:
            out.append((f"{lang}/mean_macro_f1", float(f1.mean()), 0))
    return out


def _groups(df: pd.DataFrame) -> Metrics:
    """``group_importance_<lang>.csv``: each measure of each group, by length."""
    measures = ["permutation_drop", "only_accuracy", "without_accuracy"]
    means = df.groupby(["language", "group", "length"])[measures].mean()
    return [
        (f"{lang}/{group}/{m}", float(row[m]), int(length))
        for (lang, group, length), row in means.iterrows()
        for m in measures
    ]


def _summary(df: pd.DataFrame) -> Metrics:
    """``summary.csv`` of ``stats.py``: pooled metrics and their intervals, by length."""
    cols = ["accuracy", "accuracy_lo", "accuracy_hi", "macro_f1", "gap_to_longest"]
    return [
        (f"{r['mode']}/{r['language']}/{c}", float(r[c]), int(r["length"]))
        for _, r in df.iterrows()
        for c in cols
        if c in df.columns
    ]


def _compare(df: pd.DataFrame) -> Metrics:
    """``compare_*.csv``: B minus A and the Holm-corrected McNemar p, by length."""
    cols = ["accuracy_diff", "macro_f1_diff", "mcnemar_p_holm"]
    return [
        (f"{r['mode']}/{r['language']}/{c}", float(r[c]), int(r["length"]))
        for _, r in df.iterrows()
        for c in cols
        if c in df.columns
    ]


def _compare_overall(df: pd.DataFrame) -> Metrics:
    """``compare_*_overall.csv``: mean difference and Wilcoxon p over lengths."""
    return [
        (f"{r['mode']}/{r['language']}/{r['metric']}/{c}", float(r[c]), 0)
        for _, r in df.iterrows()
        for c in ("mean_diff_b_minus_a", "wilcoxon_p")
    ]


# Output file name -> metrics read from it; the first matching pattern wins.
OUTPUT_METRICS: list[tuple[re.Pattern[str], Callable[[pd.DataFrame], Metrics]]] = [
    (re.compile(r"all_results(_cross_book)?\.csv"), _scores),
    (re.compile(r"group_importance_\w+\.csv"), _groups),
    (re.compile(r"summary\.csv"), _summary),
    (re.compile(r"compare_.+_overall\.csv"), _compare_overall),
    (re.compile(r"compare_.+\.csv"), _compare),
]


def _result_metrics(results: dict | None) -> Metrics:
    """Numbers in the ``results`` section (``stats.py``: Friedman test, plateau lengths)."""
    return [
        (_key(k.removeprefix("results.")), float(v), 0)
        for k, v in flatten(results or {}, "results")
        if isinstance(v, int | float) and not isinstance(v, bool)
    ]


def _outputs(record: dict, folder: Path) -> list[Path]:
    """The record's output files that exist inside its folder."""
    found = []
    for name in record.get("outputs") or []:
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            log.warning("%s: output %r not found next to the record; not logged", paths.shown(folder), name)
            continue
        found.append(path)
    return found


def describe(path: Path) -> RunContent:
    """The MLflow run of the record at ``path``, without touching MLflow."""
    raw = path.read_bytes()
    record = json.loads(raw)
    script = record.get("script", "")
    outputs = _outputs(record, path.parent)
    metrics = _result_metrics(record.get("results"))
    for out in outputs:
        reader = next((fn for pattern, fn in OUTPUT_METRICS if pattern.fullmatch(out.name)), None)
        if reader is not None:
            metrics += reader(pd.read_csv(out))
    resolved = path.resolve()
    rel = resolved.relative_to(paths.RESULTS_DIR) if resolved.is_relative_to(paths.RESULTS_DIR) else Path(path.name)
    return RunContent(
        experiment=EXPERIMENTS.get(script, Path(script).stem or "other"),
        run_name=(rel.parent / rel.stem.removeprefix("run_")).as_posix(),
        start_ms=_ms(record.get("started_at")),
        end_ms=_ms(record.get("finished_at")),
        params=_params(record),
        tags=_tags(record, path, hashlib.sha256(raw, usedforsecurity=False).hexdigest()),
        metrics=[(_key(k), float(v), step) for k, v, step in metrics if math.isfinite(v)],
        artifacts=[path, *outputs],
    )


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------


def _client():
    from mlflow import MlflowClient

    paths.MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    return MlflowClient(tracking_uri=tracking_uri())


def _experiment_id(client, name: str) -> str:
    found = client.get_experiment_by_name(name)
    if found is not None:
        return found.experiment_id
    return client.create_experiment(name, artifact_location=artifact_root(name))


def _batches(items: list, size: int = BATCH) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def log_record(path: Path, client=None) -> str | None:
    """Log the record at ``path`` as an MLflow run; the run id, or None if this
    exact record (same sha256) was logged before."""
    from mlflow.entities import Metric, Param, RunTag

    content = describe(path)
    client = client or _client()
    experiment_id = _experiment_id(client, content.experiment)
    sha = content.tags["record_sha256"]
    if client.search_runs([experiment_id], filter_string=f"tags.record_sha256 = '{sha}'", max_results=1):
        return None
    run = client.create_run(experiment_id, start_time=content.start_ms, run_name=content.run_name)
    run_id = run.info.run_id
    stamp = content.end_ms or content.start_ms or 0
    for batch in _batches([Param(k, v) for k, v in content.params.items()]):
        client.log_batch(run_id, params=batch)
    for batch in _batches([RunTag(k, v) for k, v in content.tags.items()]):
        client.log_batch(run_id, tags=batch)
    for batch in _batches([Metric(k, v, stamp, step) for k, v, step in content.metrics], 1000):
        client.log_batch(run_id, metrics=batch)
    for artifact in content.artifacts:
        client.log_artifact(run_id, str(artifact))
    client.set_terminated(run_id, end_time=content.end_ms)
    return run_id


def save_record(path: Path, record: dict, track: bool = True) -> None:
    """Write the run record, then log it to MLflow; a failed log only warns,
    since ``track.py sync`` can add the record later."""
    run_record.write(path, record)
    if not track:
        return
    try:
        run_id = log_record(path)
    except Exception as exc:  # the results are written; MLflow is only the index
        log.warning("MLflow: %s not logged (%s: %s); run `python track.py sync` later", paths.shown(path),
                    type(exc).__name__, exc)
        return
    if run_id:
        log.info("MLflow: logged %s as run %s", paths.shown(path), run_id)


def records(root: Path) -> list[Path]:
    """Every run record under ``root``, oldest first, outside the caches and MLflow."""
    skip = [paths.MLFLOW_DIR, paths.FEATURES_DIR, paths.PARSES_DIR]
    found = [
        p for p in root.rglob("run_*.json")
        if not any(p.is_relative_to(s) for s in skip)
    ]
    return sorted(found, key=lambda p: (json.loads(p.read_bytes()).get("started_at") or "", p.as_posix()))


def sync(root: Path | None = None) -> tuple[int, int]:
    """Log every record under ``root`` (default ``results/``) not logged yet; (logged, skipped)."""
    client = _client()
    logged = skipped = 0
    for path in records(root or paths.RESULTS_DIR):
        if log_record(path, client):
            logged += 1
            log.info("logged %s", paths.shown(path))
        else:
            skipped += 1
    return logged, skipped


def ui_command(port: int) -> tuple[list[str], dict[str, str]]:
    """The ``mlflow ui`` command for this project's database, and its environment."""
    paths.MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", tracking_uri(),
        "--default-artifact-root", (paths.MLFLOW_DIR / "artifacts").as_uri(),
        "--host", UI_HOST,
        "--port", str(port),
    ]
    return cmd, os.environ | MLFLOW_ENV
