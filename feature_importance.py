"""``python feature_importance.py`` is ``authorship importance``: same code, same run records.

Kept so the commands in run records, configs and NOTES.md still work. The
code is in ``authorship/cli/importance.py``; see ``authorship --help``.
"""

import sys

from authorship.cli.importance import main

if __name__ == "__main__":
    sys.exit(main())
