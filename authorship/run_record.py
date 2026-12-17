"""Run records: what produced a results file (code, environment, settings).

A record is a JSON file written next to the CSVs of a run. The scripts add
their own sections (corpus version, extractors, settings, data quality) to the
dict returned by :func:`start` and pass it to :func:`write`.

Paths are stored relative to the project, so records contain no user or host
names.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, UTC
from importlib import metadata
from pathlib import Path

from authorship import paths

HERE = paths.ROOT


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*args: str) -> str:
    # Application Security Requirement: git resolved to an absolute path, fixed
    # argument lists from this module only, no shell, timeout.
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("git not found on PATH")
    return subprocess.run(  # noqa: S603
        [git, "-c", "core.quotepath=false", *args],
        cwd=HERE,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes(), usedforsecurity=False).hexdigest()


def git_state() -> dict:
    """Commit plus anything that differs from it: changed tracked files (with a
    hash of ``git diff HEAD``) and untracked ``.py`` files (with their hashes)."""
    try:
        commit = _git("rev-parse", "HEAD").strip()
        status = _git("status", "--porcelain", "--untracked-files=all").splitlines()
        diff = _git("diff", "HEAD") if any(not s.startswith("??") for s in status) else ""
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "error": f"{type(exc).__name__}: {exc}"}
    changed = sorted(s[3:] for s in status if not s.startswith("??"))
    untracked = sorted(s[3:] for s in status if s.startswith("??") and s.endswith(".py"))
    state: dict = {"commit": commit, "dirty": bool(changed or untracked)}
    if changed:
        state["changed_files"] = changed
        state["diff_sha256"] = hashlib.sha256(diff.encode("utf-8"), usedforsecurity=False).hexdigest()
    if untracked:
        state["untracked_code"] = {p: _file_sha256(HERE / p) for p in untracked}
    return state


def installed_packages() -> dict[str, str]:
    """Every installed distribution and its version (like ``pip freeze``)."""
    found = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            found[name.lower()] = dist.version
    return dict(sorted(found.items()))


def start(script: str, argv: list[str] | None) -> dict:
    return {
        "script": script,
        "argv": list(sys.argv[1:] if argv is None else argv),
        "started_at": _now(),
        "git": git_state(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "packages": installed_packages(),
    }


def write(path: Path, record: dict) -> None:
    """Write ``record`` (plus ``finished_at``) atomically to ``path``."""
    record = record | {"finished_at": _now()}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)
