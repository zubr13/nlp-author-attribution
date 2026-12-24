"""The layers of the ``authorship`` package, and how to read the imports of a module.

Shared by ``tests/test_architecture.py`` (which enforces the layers) and
``tools/se_quality.py`` (which reports them). Standard library only, so the
report runs without the project's environment.
"""

from __future__ import annotations

import ast

# In dependency order; a module may import its own layer and the ones before it.
LAYERS: list[set[str]] = [
    {"paths", "seed", "logs"},
    {"corpus"},
    {"preprocessing"},
    {"extractors"},
    {"cache"},
    {"selection"},
    {"splits"},
    {"fusion"},
    {"additive"},
    {"models"},
    {"evaluation"},
    {"interpretation", "explanation", "stats"},
    {"plotting"},
    {"config", "run_record", "tracking"},
    {"runs"},
    {"cli"},
]
LAYER = {name: i for i, names in enumerate(LAYERS) for name in names}


def module_name(relpath: str) -> str:
    """``authorship/runs/common.py`` → ``authorship.runs.common``; a package's ``__init__`` → the package."""
    return relpath.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def imports(source: str) -> set[str]:
    """Modules imported by ``source``, with ``from authorship import x`` as ``authorship.x``."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            if node.module == "authorship":
                found |= {f"authorship.{alias.name}" for alias in node.names}
    return found


def layer(module: str) -> int | None:
    """Layer of an ``authorship.<top>...`` module; None for the package itself or a module with no layer."""
    parts = module.split(".")
    return LAYER.get(parts[1]) if len(parts) > 1 else None


def violations(name: str, imported: set[str], scripts: set[str]) -> list[str]:
    """Why the imports of module ``name`` break the layering: a script, or a later layer."""
    found = []
    own = layer(name)
    for target in sorted(imported):
        if target.split(".")[0] in scripts:
            found.append(f"{name} imports the script {target}")
        elif target.startswith("authorship."):
            other = layer(target)
            if own is not None and other is not None and other > own:
                found.append(f"{name} (layer {own}) imports {target} (layer {other})")
    return found
