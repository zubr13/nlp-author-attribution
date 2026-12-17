"""The package layers import only earlier layers, and nothing imports a script."""

import ast

import pytest

from authorship import paths

# In dependency order; a module may import its own layer and the ones before it.
LAYERS = [
    {"paths", "seed", "logs"},
    {"corpus"},
    {"preprocessing"},
    {"extractors"},
    {"cache"},
    {"selection"},
    {"splits"},
    {"fusion"},
    {"models"},
    {"evaluation"},
    {"interpretation", "stats"},
    {"plotting"},
    {"config", "run_record", "tracking"},
    {"runs"},
]
LAYER = {name: i for i, names in enumerate(LAYERS) for name in names}
PACKAGE = paths.ROOT / "authorship"
SCRIPTS = {p.stem for p in paths.ROOT.glob("*.py")}
MODULES = sorted(p for p in PACKAGE.rglob("*.py") if p != PACKAGE / "__init__.py")


def module_name(path) -> str:
    return ".".join(path.relative_to(paths.ROOT).with_suffix("").parts).removesuffix(".__init__")


def imports(path) -> set[str]:
    """Modules imported by ``path``, with ``from authorship import x`` as ``authorship.x``."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            if node.module == "authorship":
                found |= {f"authorship.{alias.name}" for alias in node.names}
    return found


def layer(module: str) -> int:
    return LAYER[module.split(".")[1]]


def test_every_module_has_a_layer():
    assert {module_name(p).split(".")[1] for p in MODULES} == set(LAYER)


@pytest.mark.parametrize("path", MODULES, ids=module_name)
def test_imports_point_inward(path):
    name = module_name(path)
    for imported in imports(path):
        assert imported.split(".")[0] not in SCRIPTS, f"{name} imports the script {imported}"
        if imported.startswith("authorship."):
            assert layer(imported) <= layer(name), f"{name} (layer {layer(name)}) imports {imported}"


def test_only_tracking_imports_mlflow():
    files = [*MODULES, *(paths.ROOT / f"{s}.py" for s in SCRIPTS)]
    users = {module_name(p) for p in files if any(m.split(".")[0] == "mlflow" for m in imports(p))}
    assert users <= {"authorship.tracking"}


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts_do_not_import_each_other(script):
    found = {m.split(".")[0] for m in imports(paths.ROOT / f"{script}.py")}
    assert not found & (SCRIPTS - {script})
