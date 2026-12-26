"""YAML experiment configs and their merge with the command line."""

import argparse
import json
import typing
from collections.abc import Callable

import pytest

from authorship.cli import baselines, experiment
from authorship.cli import importance as feature_importance
from authorship import config, paths
from authorship.extractors.stylometrix import PARSE_UNITS
from authorship.models import BASELINES, FUSIONS, HYBRIDS, READABLES

SCRIPTS: dict[str, tuple[type[config.RunConfig], Callable[[], argparse.ArgumentParser]]] = {
    "experiment.py": (config.ExperimentConfig, experiment.build_parser),
    "baselines.py": (config.BaselinesConfig, baselines.build_parser),
    "feature_importance.py": (config.ImportanceConfig, feature_importance.build_parser),
}
UNSEEN = paths.CONFIGS_DIR / "unseen" / "columns.yaml"  # its command has no arguments to compare
TOPICS = [paths.CONFIGS_DIR / "topics" / f"{name}.yaml" for name in ("columns", "neural_likeness")]  # nor has this one
CONFIGS = sorted(set(paths.CONFIGS_DIR.rglob("*.yaml")) - {UNSEEN, *TOPICS})
# Run record of the committed results each config reproduces.
RECORDS = {
    "experiment/main.yaml": "run_cross_book.json",
    "experiment/normalized.yaml": "normalized/run_cross_book.json",
    "experiment/uk_no_pos.yaml": "feature_sets/uk_no_pos/run_cross_book.json",
    **{f"experiment/uk_only_{g}.yaml": f"feature_sets/uk_only_{g}/run_cross_book.json"
       for g in ("Lexical", "Grammar", "PartOfSpeech", "Syntactic", "READABILITY")},
    "experiment/neural.yaml": "neural/run_cross_book.json",
    "baselines/neural.yaml": "neural/baselines/logreg/run_cross_book.json",
    "baselines/raw.yaml": "baselines/char_svm/run_cross_book.json",
    "baselines/normalized.yaml": "normalized/baselines/char_svm/run_cross_book.json",
    "baselines/fusion.yaml": "baselines/fusion_mean/run_cross_book.json",
    "baselines/hybrid.yaml": "baselines/hybrid_weighted/run_cross_book.json",
    "baselines/readable.yaml": "baselines/readable_gated/run_cross_book.json",
    "baselines/masked.yaml": "baselines/char_svm_masked/run_cross_book.json",
    "feature_importance/hybrid.yaml": "importance/cross_book/hybrid_weighted/run_uk.json",
    "feature_importance/cross_book.yaml": "importance/cross_book/run_uk.json",
}


def parse(script: str, argv: list[str]) -> tuple[dict, dict]:
    model, build = SCRIPTS[script]
    _, record = config.parse_args(build(), model, argv)
    return record["values"], record


def test_default_lengths():
    assert config.DEFAULT_LENGTHS == (
        100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1250, 1500, 2000, 2500, 3000
    )


def test_unseen_config_matches_its_committed_runs():
    values, _ = config.load_config(UNSEEN, config.UnseenConfig)
    for group in values.sets:
        record = json.loads((paths.UNSEEN_DIR / group / "run.json").read_text(encoding="utf-8"))
        assert record["config"]["values"] == values.model_dump(mode="json")


@pytest.mark.parametrize("path", TOPICS, ids=lambda p: p.stem)
def test_topics_configs_match_their_committed_runs(path):
    values, _ = config.load_config(path, config.TopicsConfig)
    record = json.loads((paths.TOPICS_DIR / values.likeness / "run.json").read_text(encoding="utf-8"))
    assert record["config"]["values"] == values.model_dump(mode="json")


def test_every_committed_result_has_a_config():
    assert sorted(c.relative_to(paths.CONFIGS_DIR).as_posix() for c in CONFIGS) == sorted(RECORDS)


# How a run executes, not what it computes: the vectors are the same for any
# number of workers and on either device (NOTES.md §19), so a run may set them
# on the command line for its machine.
EXECUTION = {"workers", "device"}


def without_execution(values: dict) -> dict:
    return {k: v for k, v in values.items() if k not in EXECUTION}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.relative_to(paths.CONFIGS_DIR).as_posix())
def test_config_matches_its_committed_run(path):
    """The config gives the same arguments as the command line of the committed run."""
    record = json.loads((paths.RESULTS_DIR / RECORDS[path.relative_to(paths.CONFIGS_DIR).as_posix()]).read_text())
    from_config, source = parse(record["script"], ["--config", str(path)])
    from_argv, _ = parse(record["script"], record["argv"])
    assert without_execution(from_config) == without_execution(from_argv)
    assert source["source"]["path"] == path.relative_to(paths.ROOT).as_posix()
    assert len(source["source"]["sha256"]) == 64


def write(tmp_path, text: str):
    path = tmp_path / "run.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_command_line_overrides_the_config(tmp_path):
    path = write(tmp_path, "script: experiment.py\nlengths: [100, 200]\nnormalize: true\nworkers: 1\n")
    values, _ = parse("experiment.py", ["--config", str(path), "--lengths", "300", "--no-normalize"])
    assert values["lengths"] == [300] and values["normalize"] is False and values["workers"] == 1


def test_defaults_without_a_config():
    values, record = parse("baselines.py", [])
    assert values == config.BaselinesConfig(script="baselines.py").model_dump()
    assert values["methods"] == list(BASELINES) and record["source"] is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("script: experiment.py\nlenghts: [100]\n", "lenghts: Extra inputs are not permitted"),
        ("script: baselines.py\n", "this config is for baselines.py"),
        ("script: experiment.py\nfeatures: [Lexical]\n", "need tag"),
        ("script: experiment.py\nfeatures: [Lexical]\ntag: ../up\n", "tag: String should match pattern"),
        ("script: experiment.py\nfeatures: ['Lexical; rm']\ntag: x\n", "features.0"),
        ("script: experiment.py\nlengths: [100, 100]\n", "lengths must not repeat"),
        ("script: experiment.py\nlengths: [5]\n", "lengths.0"),
        ("script: experiment.py\nmode: all\n", "mode"),
        ("script: experiment.py\nworkers: 100000\n", "workers"),
        ("script: experiment.py\nextractor: bert\n", "unknown extractor 'bert'"),
        ("script: experiment.py\nextractor: neural\n", "neural extractor has no en model"),
        ("- experiment.py\n", "a config is a mapping"),
        ("script: [unclosed\n", "not valid UTF-8 YAML"),
        ("script: !!python/object/apply:os.system [echo hi]\n", "not valid UTF-8 YAML"),
    ],
)
def test_invalid_configs(tmp_path, text, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace(".", r"\.")):
        config.load_config(write(tmp_path, text), config.ExperimentConfig)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("methods: [random_forest]\n", "unknown method 'random_forest'"),
        ("methods: [logreg]\nfeatures: [Lexical]\n", "need tag"),
        ("methods: [logreg, char_svm]\nfeatures: [Lexical]\ntag: x\n", "does not change char_svm"),
        ("methods: [logreg, delta]\nextractor: neural\nonly: uk\n", "extractor does not change delta"),
        ("methods: [hybrid_mean]\n", "hybrid_mean reads the neural vectors; use only: uk"),
        ("methods: [hybrid_mean]\nextractor: neural\nonly: uk\n", "hybrid_mean already reads the neural vectors"),
        ("methods: [hybrid_char_neural]\nonly: uk\nfeatures: [Lexical]\ntag: x\n", "does not change hybrid_char_neural"),
    ],
)
def test_invalid_baselines_configs(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        config.load_config(write(tmp_path, "script: baselines.py\n" + text), config.BaselinesConfig)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("method: char_svm\n", "char_svm is neither the Random Forest nor a fusion"),
        ("method: hybrid_char_neural\nonly: uk\n", "nor a fusion that reads StyloMetrix"),
        ("method: hybrid_weighted\n", "use only: uk"),
    ],
)
def test_invalid_importance_configs(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        config.load_config(write(tmp_path, "script: feature_importance.py\n" + text), config.ImportanceConfig)


def test_config_size_limit(tmp_path):
    path = write(tmp_path, "script: experiment.py\n" + "# padding\n" * 10_000)
    with pytest.raises(ValueError, match="limited to 64 KB"):
        config.load_config(path, config.ExperimentConfig)


@pytest.mark.parametrize(
    "argv",
    [["--lengths", "5"], ["--tag", "../up", "--features", "Lexical"], ["--features", "Lexical"], ["--workers", "0"]],
)
def test_invalid_command_line_values(argv, capsys):
    with pytest.raises(SystemExit):
        parse("experiment.py", argv)
    assert "error" in capsys.readouterr().err


def test_bad_config_path_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        parse("experiment.py", ["--config", str(tmp_path / "missing.yaml")])
    assert "config file not found" in capsys.readouterr().err


def test_schema_choices_match_the_code():
    values, _ = parse("baselines.py", ["--methods", *BASELINES, *FUSIONS, *HYBRIDS, *READABLES, "--only", "uk"])
    assert values["methods"] == [*BASELINES, *FUSIONS, *HYBRIDS, *READABLES]
    parse_field = config.RunConfig.model_fields["parse"].annotation
    assert typing.get_args(parse_field) == PARSE_UNITS
