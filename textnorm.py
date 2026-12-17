"""How often each text normalization rule fires, per author.

Writes ``results/normalization/changes.csv`` and ``run_changes.json``. The
rules are in ``authorship/preprocessing/textnorm.py``.
"""

from __future__ import annotations

import argparse
import logging
import sys

from authorship import config, logs, paths, run_record, tracking
from authorship.preprocessing import textnorm

log = logging.getLogger("textnorm")


def main(argv: list[str] | None = None) -> int:
    logs.setup()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_mlflow_argument(p)
    args = p.parse_args(argv)
    record = run_record.start("textnorm.py", argv)
    out_dir = paths.NORMALIZATION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    df = textnorm.change_counts()
    df.to_csv(out_dir / "changes.csv", index=False)
    table = df.pivot_table(index=["language", "author"], columns="rule", values="per_1000_tokens")
    log.info("changes per 1000 tokens:\n%s", table[list(textnorm.RULES)].to_string())
    tracking.save_record(
        out_dir / "run_changes.json",
        record | {"normalization": textnorm.describe(), "outputs": ["changes.csv"]},
        args.mlflow,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
