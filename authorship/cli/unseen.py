"""Texts the neural model cannot have read, next to texts it has read (ADR 0027).

    authorship unseen collect --config configs/unseen/columns.yaml
    authorship unseen run --config configs/unseen/columns.yaml

The config names the authors, so another choice of authors is another list
there. ``collect`` looks up which pages of the authors' sites are in the
model's training corpus (about 7 GB of transfer), downloads the texts at the
pace the sites ask for (one to two hours; an interrupted run resumes) and
writes ``columns_manifest.json``. ``books`` counts the Wikisource pages of the
Ukrainian books in the same training corpus (another 7 GB). ``run`` extracts
the missing vectors and writes ``results/unseen/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from authorship import config, logs, run_record
from authorship.runs import unseen


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["collect", "books", "run"])
    p.add_argument("--config", type=Path, required=True, metavar="YAML")
    p.add_argument("--workers", type=int, default=2, help="processes that extract vectors (default: 2)")
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    config.add_mlflow_argument(p)
    return p


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    logs.setup()
    p = build_parser(prog)
    args = p.parse_args(argv)
    try:
        settings, source = config.load_config(args.config, config.UnseenConfig)
    except ValueError as exc:
        p.error(str(exc))
    if args.action == "collect":
        unseen.collect(settings)
        return 0
    if args.action == "books":
        unseen.book_pages()
        return 0
    record = run_record.start("unseen", argv) | {
        "config": {"source": source, "values": settings.model_dump(mode="json")}
    }
    return unseen.run(settings, args, record)
