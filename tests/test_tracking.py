"""Run records as MLflow runs: what is logged, and logging each record once."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime

import pandas as pd
import pytest

from authorship.cli import baselines, experiment
from authorship.cli import importance as feature_importance
from authorship.cli import stats
from authorship import paths, tracking


@pytest.fixture
def results(tmp_path, monkeypatch):
    root = tmp_path / "results"
    monkeypatch.setattr(paths, "RESULTS_DIR", root)
    monkeypatch.setattr(paths, "MLFLOW_DIR", root / "mlflow")
    return root


def write_record(folder, name, record, files=None):
    folder.mkdir(parents=True, exist_ok=True)
    for file_name, df in (files or {}).items():
        df.to_csv(folder / file_name, index=False)
    path = folder / name
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def classification_record(**extra):
    return {
        "script": "experiment.py",
        "argv": ["--only", "uk", "--tag", "small"],
        "started_at": "2026-10-31T09:00:00Z",
        "finished_at": "2026-10-31T09:10:00Z",
        "git": {"commit": "abc123", "dirty": True, "diff_sha256": "d1ff"},
        "corpus": {"corpus_version": "c0ffee", "manifest_matches": True},
        "extractors": {"uk": {"version_id": "33c0924473d6", "metrics": ["L_TTR", "G_PAST"]}},
        "feature_set": {"tag": "small", "features": {"uk": ["L_TTR"]}},
        "settings": {"lengths": [100, 200], "normalization": None, "classifier": {"n_estimators": 300}},
        "mode": "cross_book",
        "outputs": ["all_results_cross_book.csv", "predictions_cross_book.csv", "missing.csv"],
    } | extra


SCORES = pd.DataFrame({
    "mode": "cross_book",
    "language": "uk",
    "length": [100, 100, 200, 200],
    "round": [0, 1, 0, 1],
    "accuracy": [0.4, 0.6, 0.7, 0.9],
    "macro_f1": [0.3, 0.5, 0.6, 0.8],
})


def test_a_classification_record_becomes_params_curves_and_artifacts(results, caplog):
    folder = results / "feature_sets" / "small"
    path = write_record(folder, "run_cross_book.json", classification_record(), {
        "all_results_cross_book.csv": SCORES,
        "predictions_cross_book.csv": pd.DataFrame({"predicted": ["a"]}),
    })
    with caplog.at_level(logging.WARNING):
        run = tracking.describe(path)

    assert (run.experiment, run.run_name) == ("classification", "feature_sets/small/cross_book")
    start = datetime(2026, 10, 31, 9, tzinfo=UTC).timestamp() * 1000
    assert (run.start_ms, run.end_ms) == (start, start + 600_000)
    assert {k: run.params[k] for k in ("method", "mode", "feature_set", "normalize", "corpus.corpus_version")} == {
        "method": "random_forest", "mode": "cross_book", "feature_set": "small", "normalize": "false",
        "corpus.corpus_version": "c0ffee",
    }
    assert run.params["extractors.uk.version_id"] == "33c0924473d6"
    assert run.params["settings.classifier.n_estimators"] == "300"
    assert run.tags["mlflow.source.git.commit"] == "abc123"
    assert len(run.tags["record_sha256"]) == 64
    metrics = {(k, step): v for k, v, step in run.metrics}
    assert metrics[("uk/accuracy", 100)] == pytest.approx(0.5)
    assert metrics[("uk/accuracy", 200)] == pytest.approx(0.8)
    assert metrics[("uk/macro_f1", 200)] == pytest.approx(0.7)
    assert metrics[("uk/mean_accuracy", 0)] == pytest.approx(0.65)
    assert [p.name for p in run.artifacts] == ["run_cross_book.json", "all_results_cross_book.csv",
                                               "predictions_cross_book.csv"]
    assert "missing.csv" in caplog.text


def test_outputs_outside_the_record_folder_are_not_logged(results, tmp_path):
    (tmp_path / "secret.csv").write_text("x\n1\n")
    path = write_record(results, "run_within_book.json", classification_record(outputs=["../secret.csv"]))
    assert [p.name for p in tracking.describe(path).artifacts] == ["run_within_book.json"]


def test_a_stats_record_logs_its_results_and_inputs(results):
    record = {
        "script": "stats.py",
        "command": "friedman",
        "inputs": [{"label": "rf", "path": "results/predictions_cross_book.csv", "sha256": "1"}],
        "settings": {"n_boot": 2000},
        "results": {"test": {"friedman_p": 1e-5, "iman_davenport_F": float("inf"), "mean_rank": {"rf": 1.5}}},
        "outputs": [],
    }
    run = tracking.describe(write_record(results / "stats", "run_friedman_x.json", record))
    assert run.experiment == "stats" and run.run_name == "stats/friedman_x"
    assert run.params["input.rf"] == "results/predictions_cross_book.csv"
    assert {k: v for k, v, _ in run.metrics} == {"test.friedman_p": 1e-5, "test.mean_rank.rf": 1.5}


def test_params_are_cut_to_the_mlflow_limit():
    long = tracking._text(["x" * 10] * 1000)
    assert len(long) == tracking.MAX_PARAM_LENGTH and long.endswith("…")
    assert dict(tracking.flatten({"a": {"b": [1, 2]}, "c": [{"d": 3}]}, "s")) == {"s.a.b": [1, 2], "s.c.0.d": 3}


def test_a_failed_log_keeps_the_record(results, monkeypatch, caplog):
    def fail(path):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(tracking, "log_record", fail)
    path = results / "run_within_book.json"
    results.mkdir()
    with caplog.at_level(logging.WARNING):
        tracking.save_record(path, {"script": "experiment.py"})
    assert json.loads(path.read_text())["script"] == "experiment.py"
    assert "track.py sync" in caplog.text


@pytest.mark.parametrize(
    ("parser", "argv"),
    [
        (experiment.build_parser, []),
        (baselines.build_parser, []),
        (feature_importance.build_parser, []),
        (stats.build_parser, ["summary"]),
    ],
)
def test_scripts_log_to_mlflow_unless_told_not_to(parser, argv):
    assert parser().parse_args(argv).mlflow is True
    assert parser().parse_args([*argv, "--no-mlflow"]).mlflow is False


def test_importing_tracking_turns_mlflow_telemetry_off():
    assert all(os.environ[name] == value for name, value in tracking.MLFLOW_ENV.items())


def test_every_experiment_name_is_for_an_existing_script():
    assert all((paths.ROOT / script).is_file() for script in tracking.EXPERIMENTS)


@pytest.mark.slow
def test_log_record_and_sync_log_every_record_once(results):
    from mlflow import MlflowClient
    from mlflow.telemetry import get_telemetry_client

    assert get_telemetry_client() is None
    first = write_record(results, "run_cross_book.json", classification_record(),
                         {"all_results_cross_book.csv": SCORES})
    second = write_record(results / "stats", "run_summary.json",
                          {"script": "stats.py", "command": "summary", "results": {"plateau_length": {"cross_book/uk": 900}}})

    run_id = tracking.log_record(first)
    assert run_id and tracking.log_record(first) is None
    assert tracking.sync() == (1, 1)
    assert tracking.sync() == (0, 2)

    client = MlflowClient(tracking_uri=tracking.tracking_uri())
    run = client.get_run(run_id)
    assert run.info.run_name == "cross_book" and run.info.start_time == tracking.describe(first).start_ms
    assert run.data.params["method"] == "random_forest"
    history = client.get_metric_history(run_id, "uk/accuracy")
    assert [m.step for m in history] == [100, 200]
    assert [m.value for m in history] == pytest.approx([0.5, 0.8])
    assert {a.path for a in client.list_artifacts(run_id)} == {"run_cross_book.json", "all_results_cross_book.csv"}
    assert tracking.describe(second).run_name == "stats/summary"
    assert run.info.user_id == "unknown"
