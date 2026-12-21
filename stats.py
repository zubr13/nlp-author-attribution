"""``python stats.py`` is ``authorship stats``: same code, same run records.

Kept so the commands in run records, configs and NOTES.md still work. The
code is in ``authorship/cli/stats.py``; see ``authorship --help``.
"""

import sys

from authorship.cli.stats import main

if __name__ == "__main__":
    sys.exit(main())
