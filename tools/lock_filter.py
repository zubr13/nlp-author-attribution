"""Print a hashed requirements lock without some of its packages.

CI installs ``requirements.lock`` as it is, except for torch: the lock pins the
PyPI wheel, which on Linux is the CUDA build and needs NVIDIA libraries that
``--no-deps`` does not install. CI drops it here and installs the CPU build of
the same version from the PyTorch index instead::

    python tools/lock_filter.py requirements.lock --drop torch > ci.lock

An entry is the line naming the package and its ``--hash`` continuation lines;
comment lines between entries (``# via ...``) are dropped with the entry they
follow.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:==|@|\[|\s|\\|$)")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def drop(text: str, names: set[str]) -> str:
    """``text`` without the entries of the packages in ``names`` (compared as normalized names)."""
    wanted = {normalize(n) for n in names}
    out: list[str] = []
    skipping = False
    for line in text.splitlines(keepends=True):
        m = NAME.match(line)
        if m:  # the first line of an entry
            skipping = normalize(m.group(1)) in wanted
        if not skipping:
            out.append(line)
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("lock", type=Path)
    p.add_argument("--drop", nargs="+", required=True, metavar="NAME")
    args = p.parse_args(argv)
    text = args.lock.read_text(encoding="utf-8")
    result = drop(text, set(args.drop))
    missing = {normalize(n) for n in args.drop} - {
        normalize(m.group(1)) for line in text.splitlines() if (m := NAME.match(line))
    }
    if missing:
        p.error(f"not in {args.lock}: {', '.join(sorted(missing))}")
    sys.stdout.write(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
