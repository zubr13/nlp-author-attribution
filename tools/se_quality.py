"""Software-quality report of a change: its footprint, and the architecture before and after.

Usage::

    python tools/se_quality.py BASE..HEAD [--module PATH ...] [--tests]
    python tools/se_quality.py BASE..            # BASE against the working tree

Prints a markdown report (see ``docs/quality-model.md``):

1. **Footprint**: files and lines added/removed in the range, split by where
   they are: the new module(s) named with ``--module`` (a file or a folder),
   other code, tests, configuration, docs and results. "Outside the new
   module" (code, tests and configuration) is the modifiability metric.
2. **Architecture** at both ends of the range, read from git without a
   checkout: modules and lines of ``authorship/``, internal import edges,
   layer violations (the layers of ``tools/layers.py``), modules with no
   layer, entry scripts, test functions, and ``"en"``/``"uk"`` literals
   (how hard-coded the languages are).
3. With ``--tests``: fast tests collected by pytest and, if pytest-cov is
   installed, line coverage of ``authorship/`` (working tree only; needs the
   project's environment).

Standard library only, so the footprint and architecture parts run with any
Python ≥ 3.10, without the project's environment.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):  # run as a script: make ``tools`` importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.layers import imports, layer, module_name, violations  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "authorship"
LANGUAGE_CODES = {"en", "uk"}
CATEGORIES = ("module", "code", "tests", "config", "docs", "results")
OUTSIDE = ("code", "tests", "config")


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(  # noqa: S603  (fixed git arguments, no shell)
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True  # noqa: S607
    ).stdout


# ---------------------------------------------------------------- footprint


def category(path: str, modules: list[str]) -> str:
    """Where a changed file belongs in the footprint."""
    for m in modules:
        m = m.rstrip("/")
        if path == m or path.startswith(m + "/"):
            return "module"
    if path.startswith("results/"):
        return "results"
    if path.startswith("tests/"):
        return "tests"
    if path.startswith("docs/") or path.endswith(".md") or path.startswith("papers/"):
        return "docs"
    if path.endswith(".py"):
        return "code"
    return "config"


@dataclass
class Footprint:
    files: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CATEGORIES, 0))
    added: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CATEGORIES, 0))
    removed: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CATEGORIES, 0))
    paths: dict[str, list[str]] = field(default_factory=lambda: {c: [] for c in CATEGORIES})

    def add(self, path: str, added: int, removed: int, modules: list[str]) -> None:
        c = category(path, modules)
        self.files[c] += 1
        self.added[c] += added
        self.removed[c] += removed
        self.paths[c].append(path)

    def outside(self) -> tuple[int, int, int]:
        return (
            sum(self.files[c] for c in OUTSIDE),
            sum(self.added[c] for c in OUTSIDE),
            sum(self.removed[c] for c in OUTSIDE),
        )


def parse_numstat(text: str) -> list[tuple[str, int, int]]:
    """``git diff --numstat`` lines as (path, added, removed); binary files count 0 lines."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        a, r, path = line.split("\t", 2)
        if " => " in path:  # rename: keep the new path
            path = re.sub(r"\{[^{}]* => ([^{}]*)\}", r"\1", path)
            path = path.split(" => ")[-1].replace("//", "/")
        rows.append((path, int(a) if a != "-" else 0, int(r) if r != "-" else 0))
    return rows


def footprint(base: str, head: str | None, modules: list[str], cwd: Path = ROOT) -> Footprint:
    """Footprint of ``base..head``; ``head`` None compares with the working tree, untracked files included."""
    fp = Footprint()
    rng = [base, head] if head else [base]
    for path, a, r in parse_numstat(git("diff", "--numstat", "-M", *rng, cwd=cwd)):
        fp.add(path, a, r, modules)
    if head is None:
        for path in git("ls-files", "--others", "--exclude-standard", cwd=cwd).splitlines():
            try:
                n = len((cwd / path).read_text(encoding="utf-8").splitlines())
            except (UnicodeDecodeError, OSError):
                n = 0
            fp.add(path, n, 0, modules)
    return fp


# ---------------------------------------------------------- architecture


class Tree:
    """The files of a revision (``rev`` None: the working tree), read without a checkout."""

    def __init__(self, rev: str | None, cwd: Path = ROOT):
        self.rev, self.cwd = rev, cwd

    def files(self, prefix: str = "") -> list[str]:
        if self.rev:
            out = git("ls-tree", "-r", "--name-only", self.rev, "--", prefix or ".", cwd=self.cwd)
        else:
            out = git("ls-files", "--cached", "--others", "--exclude-standard", "--", prefix or ".", cwd=self.cwd)
        return sorted(p for p in out.splitlines() if self.rev or (self.cwd / p).exists())

    def read(self, path: str) -> str:
        if self.rev:
            return git("show", f"{self.rev}:{path}", cwd=self.cwd)
        return (self.cwd / path).read_text(encoding="utf-8")


def nonblank(source: str) -> int:
    return sum(1 for line in source.splitlines() if line.strip())


def language_literals(source: str) -> int:
    """String constants that are exactly a language code (``"en"``, ``"uk"``), docstrings excluded."""
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value in LANGUAGE_CODES and id(node) not in docstrings
    )


@dataclass
class Architecture:
    modules: int = 0
    module_lines: int = 0
    import_edges: int = 0
    layer_violations: list[str] = field(default_factory=list)
    unlayered: list[str] = field(default_factory=list)
    scripts: int = 0
    script_lines: int = 0
    test_functions: int = 0
    language_literals: int = 0
    language_literal_files: int = 0

    def rows(self) -> list[tuple[str, int]]:
        return [
            ("Modules in `authorship/`", self.modules),
            ("Non-blank lines in `authorship/`", self.module_lines),
            ("Internal import edges (module → module)", self.import_edges),
            ("Layer violations", len(self.layer_violations)),
            ("Modules with no layer", len(self.unlayered)),
            ("Entry scripts", self.scripts),
            ("Non-blank lines in entry scripts", self.script_lines),
            ("Test functions", self.test_functions),
            ('`"en"`/`"uk"` literals in code', self.language_literals),
            ("Files with such literals", self.language_literal_files),
        ]


def architecture(tree: Tree) -> Architecture:
    arch = Architecture()
    top_files = [p for p in tree.files() if "/" not in p and p.endswith(".py")]
    scripts = {p.removesuffix(".py") for p in top_files}
    edges: set[tuple[str, str]] = set()
    lit_files = 0
    for path in tree.files(PACKAGE):
        if not path.endswith(".py"):
            continue
        source = tree.read(path)
        name = module_name(path)
        found = imports(source)
        if path != f"{PACKAGE}/__init__.py":
            arch.modules += 1
            if layer(name) is None:
                arch.unlayered.append(name)
        arch.module_lines += nonblank(source)
        edges |= {(name, t) for t in found if t.startswith(f"{PACKAGE}.") and t != name}
        arch.layer_violations += violations(name, found, scripts)
        n = language_literals(source)
        arch.language_literals += n
        lit_files += n > 0
    for path in top_files:
        source = tree.read(path)
        arch.scripts += 1
        arch.script_lines += nonblank(source)
        n = language_literals(source)
        arch.language_literals += n
        lit_files += n > 0
    arch.language_literal_files = lit_files
    arch.import_edges = len(edges)
    for path in tree.files("tests"):
        if path.endswith(".py"):
            arch.test_functions += len(re.findall(r"^(?:async )?def test_", tree.read(path), re.M))
    return arch


# ------------------------------------------------------------------ tests


def pytest_report() -> list[str]:
    """Fast tests collected, and coverage of ``authorship/`` if pytest-cov is installed (working tree)."""
    lines = []
    collect = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True,
    )
    m = re.search(r"(\d+)(?:/\d+)? tests? collected", collect.stdout)
    if m:
        lines.append(f"- Fast tests collected: {m.group(1)}")
    else:
        last = (collect.stdout.strip() or collect.stderr.strip() or "no output").splitlines()[-1]
        lines.append(f"- Fast tests collected: unknown (pytest: {last})")
    try:
        import pytest_cov  # noqa: F401
    except ImportError:
        lines.append("- Coverage: not measured (pytest-cov is not installed)")
        return lines
    cov = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "-q", f"--cov={PACKAGE}", "--cov-report=term", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True,
    )
    total = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+%)", cov.stdout, re.M)
    lines.append(f"- Line coverage of `{PACKAGE}/`: {total.group(1) if total else 'unknown'}")
    return lines


# ----------------------------------------------------------------- report


def short(rev: str | None) -> str:
    return git("rev-parse", "--short", rev).strip() if rev else "working tree"


def report(base: str, head: str | None, modules: list[str], with_tests: bool = False) -> str:
    fp = footprint(base, head, modules)
    before, after = architecture(Tree(base)), architecture(Tree(head))
    a, b = short(base), short(head)
    out = [f"## se-quality: `{a}` → `{b}`", ""]
    if modules:
        out.append("New module(s): " + ", ".join(f"`{m}`" for m in modules))
        out.append("")
    out += ["### Footprint", "", "| Where | Files | Lines added | Lines removed |", "|---|---:|---:|---:|"]
    for c in CATEGORIES:
        if fp.files[c] or c == "module":
            out.append(f"| {c} | {fp.files[c]} | +{fp.added[c]} | −{fp.removed[c]} |")
    f, ad, rm = fp.outside()
    out.append(f"| **outside the new module** (code, tests, config) | **{f}** | **+{ad}** | **−{rm}** |")
    out += ["", "### Architecture", "", f"| Metric | `{a}` | `{b}` | Δ |", "|---|---:|---:|---:|"]
    for (label, x), (_, y) in zip(before.rows(), after.rows(), strict=True):
        out.append(f"| {label} | {x} | {y} | {y - x:+d} |")
    problems = after.layer_violations + [f"{m} has no layer in tools/layers.py" for m in after.unlayered]
    if problems:
        out += ["", "Problems at the end of the range:", ""] + [f"- {p}" for p in problems]
    if with_tests:
        out += ["", "### Tests (working tree)", ""] + pytest_report()
    return "\n".join(out) + "\n"


def parse_range(rng: str) -> tuple[str, str | None]:
    if ".." not in rng:
        raise argparse.ArgumentTypeError("give a range BASE..HEAD, or BASE.. for the working tree")
    base, head = rng.split("..", 1)
    return base, head or None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("range", type=parse_range, help="BASE..HEAD, or BASE.. for BASE against the working tree")
    p.add_argument("--module", action="append", default=[], metavar="PATH",
                   help="the new module (a file or folder) of the change; repeatable")
    p.add_argument("--tests", action="store_true", help="also collect tests and measure coverage (working tree)")
    args = p.parse_args(argv)
    base, head = args.range
    print(report(base, head, args.module, args.tests), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())

