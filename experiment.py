"""``python experiment.py`` is ``authorship experiment``: same code, same run records.

Kept so the commands in run records, configs and NOTES.md still work. The
code is in ``authorship/cli/experiment.py``; see ``authorship --help``.
"""

import sys

from authorship.cli.experiment import main

if __name__ == "__main__":
    sys.exit(main())
