"""The package layers import only earlier layers, and nothing imports a script."""

import pytest

from authorship import paths
from tools.layers import LAYER, imports, module_name, violations

PACKAGE = paths.ROOT / "authorship"
SCRIPTS = {p.stem for p in paths.ROOT.glob("*.py")}
MODULES = sorted(p for p in PACKAGE.rglob("*.py") if p != PACKAGE / "__init__.py")


def rel(path) -> str:
    return path.relative_to(paths.ROOT).as_posix()


def imports_of(path) -> set[str]:
    return imports(path.read_text(encoding="utf-8"))


def test_every_module_has_a_layer():
    assert {module_name(rel(p)).split(".")[1] for p in MODULES} == set(LAYER)


@pytest.mark.parametrize("path", MODULES, ids=lambda p: module_name(rel(p)))
def test_imports_point_inward(path):
    assert violations(module_name(rel(path)), imports_of(path), SCRIPTS) == []


def test_only_tracking_imports_mlflow():
    files = [*MODULES, *(paths.ROOT / f"{s}.py" for s in SCRIPTS)]
    users = {module_name(rel(p)) for p in files if any(m.split(".")[0] == "mlflow" for m in imports_of(p))}
    assert users <= {"authorship.tracking"}


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts_do_not_import_each_other(script):
    found = {m.split(".")[0] for m in imports_of(paths.ROOT / f"{script}.py")}
    assert not found & (SCRIPTS - {script})
