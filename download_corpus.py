"""``python download_corpus.py`` is ``authorship download``: same code, same run records.

Kept so the commands in run records, configs and NOTES.md still work. The
code is in ``authorship/cli/download.py``; see ``authorship --help``.
"""

import sys

from authorship.cli.download import main

if __name__ == "__main__":
    sys.exit(main())
