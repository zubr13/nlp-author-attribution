"""The ``authorship`` command and the scripts in the project folder run the same code."""

from __future__ import annotations

import importlib

import pytest

from authorship import cli, paths


@pytest.mark.parametrize("name", sorted(cli.COMMANDS))
def test_script_and_command_share_main(name):
    command = cli.COMMANDS[name]
    if command.script is None:
        pytest.skip(f"{name} has no script")
    module = importlib.import_module(f"authorship.cli.{command.module}")
    script = importlib.import_module(command.script.removesuffix(".py"))
    assert script.main is module.main


def test_every_script_in_the_project_folder_is_a_command():
    scripts = {p.name for p in paths.ROOT.glob("*.py")}
    assert scripts == {c.script for c in cli.COMMANDS.values() if c.script}


@pytest.mark.parametrize("name", sorted(cli.COMMANDS))
def test_run_records_keep_the_script_name(name):
    """Records, configs and MLflow name a command by its script, whichever entry point ran it."""
    command = cli.COMMANDS[name]
    source = (paths.ROOT / "authorship" / "cli" / f"{command.module}.py").read_text(encoding="utf-8")
    if command.script is None:
        assert "run_record.start(" not in source
    elif "run_record.start(" in source:
        assert f'run_record.start("{command.script}"' in source


@pytest.mark.parametrize("name", sorted(cli.COMMANDS))
def test_help_of_every_command(name, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([name, "--help"])
    assert exc.value.code == 0
    assert f"usage: authorship {name}" in capsys.readouterr().out


def test_dispatch_passes_arguments_and_prog(monkeypatch):
    seen: dict[str, object] = {}

    def fake_main(argv, prog):
        seen.update(argv=argv, prog=prog)
        return 7

    module = importlib.import_module("authorship.cli.experiment")
    monkeypatch.setattr(module, "main", fake_main)
    assert cli.main(["experiment", "--only", "uk", "--lengths", "100"]) == 7
    assert seen == {"argv": ["--only", "uk", "--lengths", "100"], "prog": "authorship experiment"}


def test_usage_and_unknown_commands(capsys):
    assert cli.main(["--help"]) == 0
    assert "experiment" in capsys.readouterr().out
    assert cli.main([]) == 2
    assert cli.main(["nope"]) == 2
    assert "unknown command 'nope'" in capsys.readouterr().err
