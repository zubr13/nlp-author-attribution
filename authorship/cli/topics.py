"""What every method loses when an author writes about something new (ADR 0029).

    authorship topics count --config configs/topics/columns.yaml
    authorship topics run --config configs/topics/columns.yaml
    authorship topics run --config configs/topics/neural_likeness.yaml

``count`` shows how many texts every author has on a few broad topics
(``results/topics/counts.csv``). ``run`` tests every column with training texts
that are close to it in topic or far from it, and writes ``results/topics/<likeness>/``.
Both read the texts of ``authorship unseen collect``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from authorship import config, logs, run_record
from authorship.runs import topics


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["count", "run"])
    p.add_argument("--config", type=Path, required=True, metavar="YAML")
    p.add_argument("--workers", type=int, default=2, help="processes that extract vectors and train (default: 2)")
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    config.add_mlflow_argument(p)
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    p = build_parser(prog)
    args = p.parse_args(argv)
    try:
        settings, source = config.load_config(args.config, config.TopicsConfig)
    except ValueError as exc:
        p.error(str(exc))
    if args.action == "count":
        if not settings.topics:
            p.error("this config names no topics to count")
        topics.count(settings)
        return 0
    record = run_record.start("topics", argv) | {
        "config": {"source": source, "values": settings.model_dump(mode="json")}
    }
    return topics.run(settings, args, record)
