"""``python baselines.py`` is ``authorship baselines``: same code, same run records.

Kept so the commands in run records, configs and NOTES.md still work. The
code is in ``authorship/cli/baselines.py``; see ``authorship --help``.
"""

import sys

from authorship.cli.baselines import main

if __name__ == "__main__":
    sys.exit(main())
