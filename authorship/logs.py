"""Log format of the scripts and of extraction worker processes."""

from __future__ import annotations

import logging


def setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
