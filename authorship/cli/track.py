"""MLflow index of the run records in ``results/``.

``experiment.py``, ``baselines.py``, ``feature_importance.py``, ``stats.py``
and ``textnorm.py`` log each run record to MLflow as they write it (turn this
off with ``--no-mlflow``). The files in ``results/`` stay the source of truth.

    authorship track sync          # log every record not logged yet (e.g. after a fresh clone)
    authorship track ui            # browse the runs at http://127.0.0.1:5000

The database and artifacts are in ``results/mlflow/`` (not in git); delete
the folder and run ``sync`` to rebuild them from ``results/``.
"""

from __future__ import annotations

import argparse
import logging
import subprocess

from authorship import logs, paths, tracking

log = logging.getLogger("track")


def _port(value: str) -> int:
    port = int(value)
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError("use a port from 1024 to 65535")
    return port


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("sync", help="log every run record in results/ that MLflow does not have yet")
    ui = sub.add_parser("ui", help=f"start the MLflow UI on {tracking.UI_HOST}")
    ui.add_argument("--port", type=_port, default=5000, help="port (default 5000)")
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    args = build_parser(prog).parse_args(argv)
    if args.command == "sync":
        logged, skipped = tracking.sync()
        log.info("MLflow: %d records logged, %d already there (%s)", logged, skipped, paths.shown(paths.MLFLOW_DIR))
        return 0
    cmd, env = tracking.ui_command(args.port)
    log.info("MLflow UI at http://%s:%d (Ctrl+C stops it)", tracking.UI_HOST, args.port)
    try:
        # A foreground server stopped with Ctrl+C, so no timeout; fixed arguments, no shell.
        return subprocess.run(cmd, env=env, check=False).returncode  # noqa: S603
    except KeyboardInterrupt:
        return 0

