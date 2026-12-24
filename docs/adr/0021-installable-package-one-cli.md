# 0021. An installable package with one `authorship` command

- **Status:** Accepted (2026-12-21)
- **Source:** plan step 1; `pyproject.toml`, `authorship/cli/`, the scripts in the project folder, `tests/test_cli.py`
- **Quality attributes:** installability and usability (scenario U2), modularity

## Context
The system was eight scripts in the project folder, each with its own
argument parser, found by the tests through `pythonpath = ["."]`.
`pyproject.toml` had no build system and no dependencies, so the project
could not be installed, and there was no single entry point for the
attribution tool of plan step 16 to join. Run records, YAML configs
(`script: experiment.py`) and MLflow experiment names identify a run by its
script, and the committed records hold those commands.

## Decision
- The scripts' code moves into `authorship/cli/`, one module per command,
  as a new top layer above `runs` (enforced by the layer test).
- `authorship <command>` dispatches to the module's `main(argv, prog)`. The
  commands are listed in `cli.COMMANDS` with the script each one replaces.
- The scripts in the project folder stay, as three-line shims that call the
  same `main`. Run records keep naming a run by its script, whichever entry
  point ran it, so configs, records and MLflow stay valid.
- `pyproject.toml` gains a setuptools build, the `authorship` entry point,
  and dependencies read from `requirements.txt` (one source). The tested
  environment is still the lock, installed first; the package is installed
  on top with `pip install --no-deps -e .`.

## Alternatives considered
- Remove the root scripts: would break every command in NOTES.md, the README
  history and the `argv` of committed run records.
- A CLI framework (typer, click): would rewrite eight working parsers that
  the configs and their tests depend on, for no behavioural gain.
- A non-editable install: `authorship.paths` locates the corpus, configs and
  results relative to the package, so the package is meant to be installed
  from the repository (editable).

## Consequences
- One documented entry point; a new command is a module and one
  `COMMANDS` entry. The attribution tool (step 16) becomes
  `authorship attribute`.
- Tests and the layer check cover the CLI: every script and command share
  one `main`, every command's `--help` works, and records keep the script
  name.

## Measured effect
`se-quality 48d74b9..3ff4a4b`: entry-script lines 462 → 64; 9 new modules in
`authorship/cli/` (+660 lines, about 470 of them moved from the scripts; the
tool counts a move whose old path stays as a shim as new lines); layer
violations stay 0. CI run `50801447743`: `pip install --no-deps -e .` works,
`authorship experiment --list-features` and `python experiment.py
--list-features` give identical output; 236 fast tests (36 new: 27 CLI tests and 9 layer checks) and 5 slow
tests pass; coverage 58.1% → 60.9%.
