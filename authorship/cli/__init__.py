"""The ``authorship`` command: one entry point for every step of the experiment.

    authorship experiment --config configs/experiment/main.yaml
    authorship stats summary
    authorship <command> --help

Each command is a module of this package with ``main(argv, prog)``. The
scripts in the project folder (``python experiment.py`` …) call the same
``main``, so both entry points run identical code, and run records, configs
and MLflow keep naming a command by its script (``Command.script``). Commands
added after the scripts (``cache``, ``unseen``, ``explain``, ``topics``) have no script.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    module: str  # in authorship.cli
    script: str | None  # the script in the project folder, and the name run records use
    summary: str


COMMANDS: dict[str, Command] = {
    "download": Command("download", "download_corpus.py", "download the corpora and rebuild corpus_manifest.json"),
    "experiment": Command("experiment", "experiment.py", "Random Forest on StyloMetrix features, by text length"),
    "baselines": Command("baselines", "baselines.py", "baselines and late fusion on the same splits"),
    "importance": Command("importance", "feature_importance.py", "feature-group importance on unseen books"),
    "stats": Command("stats", "stats.py", "bootstrap intervals and tests on saved predictions"),
    "unseen": Command("unseen", None, "the methods on texts the neural model cannot have read"),
    "explain": Command("explain", None, "what the decisions of the readable model rest on, and whether that is true"),
    "topics": Command("topics", None, "what every method loses when an author writes about something new"),
    "textnorm": Command("textnorm", "textnorm.py", "how often each normalization rule fires"),
    "plot": Command("plot", "plot.py", "accuracy-by-length figure"),
    "track": Command("track", "track.py", "MLflow index of the run records (sync, ui)"),
    "cache": Command("cache", None, "fetch the published feature cache, or pack a new one"),
}

PROG = "authorship"


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [f"usage: {PROG} <command> [options]", "", "commands:"]
    lines += [f"  {name:<{width}}  {cmd.summary}" for name, cmd in COMMANDS.items()]
    lines += ["", f"'{PROG} <command> --help' shows the options of a command."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print(usage(), file=sys.stderr)
        return 2
    if args[0] in ("-h", "--help"):
        print(usage())
        return 0
    name, rest = args[0], args[1:]
    if name not in COMMANDS:
        print(f"{PROG}: unknown command {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(f"authorship.cli.{COMMANDS[name].module}")
    return module.main(rest, prog=f"{PROG} {name}")
