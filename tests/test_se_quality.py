"""The se-quality report: footprint of a change, architecture metrics, on a tiny git repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.se_quality import Tree, architecture, category, footprint, language_literals, parse_numstat, report


def run(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603  (fixed git arguments, no shell)
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],  # noqa: S607
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def commit(repo: Path, message: str) -> str:
    run(repo, "add", "-A")
    run(repo, "commit", "-q", "-m", message)
    return run(repo, "rev-parse", "HEAD")


BASE = {
    "authorship/__init__.py": '"""Package."""\n',
    "authorship/paths.py": 'ROOT = "x"\n',
    "authorship/models.py": 'from authorship import paths\n\nLANGS = ["en", "uk"]\n',
    "authorship/runs/__init__.py": "",
    "authorship/runs/common.py": "from authorship.models import LANGS\n",
    "experiment.py": 'from authorship.runs import common\n\nLANG = "uk"\n',
    "tests/test_a.py": "def test_one():\n    pass\n",
    "README.md": "# x\n",
}


@pytest.fixture
def repo(tmp_path) -> Path:
    run(tmp_path, "init", "-q")
    write(tmp_path, BASE)
    commit(tmp_path, "base")
    return tmp_path


def test_category():
    modules = ["authorship/fusion.py", "authorship/extractors/neural/"]
    assert category("authorship/fusion.py", modules) == "module"
    assert category("authorship/extractors/neural/x.py", modules) == "module"
    assert category("authorship/fusion_utils.py", modules) == "code"  # a prefix of the name is not the module
    assert category("tests/test_fusion.py", modules) == "tests"
    assert category("configs/baselines/fusion.yaml", modules) == "config"
    assert category("NOTES.md", modules) == "docs"
    assert category("results/all_results.csv", modules) == "results"


def test_parse_numstat_renames_and_binaries():
    text = "3\t1\tauthorship/{old.py => new.py}\n-\t-\tresults/plot.png\n2\t0\ta.py => b.py\n"
    assert parse_numstat(text) == [("authorship/new.py", 3, 1), ("results/plot.png", 0, 0), ("b.py", 2, 0)]


def test_language_literals_skip_docstrings():
    source = '"""uk"""\n\ndef f():\n    """en"""\n    return "uk", "en", "english"\n'
    assert language_literals(source) == 2


def test_footprint_splits_new_module_from_the_rest(repo):
    base = run(repo, "rev-parse", "HEAD")
    write(repo, {
        "authorship/fusion.py": "A = 1\nB = 2\n",
        "authorship/models.py": BASE["authorship/models.py"] + "from authorship import fusion\n",
        "tests/test_fusion.py": "def test_f():\n    pass\n",
    })
    head = commit(repo, "fusion")
    fp = footprint(base, head, ["authorship/fusion.py"], cwd=repo)
    assert (fp.files["module"], fp.added["module"]) == (1, 2)
    assert (fp.files["code"], fp.added["code"]) == (1, 1)
    assert (fp.files["tests"], fp.added["tests"]) == (1, 2)
    assert fp.outside() == (2, 3, 0)


def test_footprint_of_working_tree_counts_untracked_files(repo):
    base = run(repo, "rev-parse", "HEAD")
    write(repo, {"authorship/new.py": "X = 1\n", "README.md": "# y\n"})
    fp = footprint(base, None, ["authorship/new.py"], cwd=repo)
    assert (fp.files["module"], fp.added["module"]) == (1, 1)
    assert (fp.files["docs"], fp.added["docs"], fp.removed["docs"]) == (1, 1, 1)


def test_architecture_metrics_at_a_revision(repo):
    arch = architecture(Tree(run(repo, "rev-parse", "HEAD"), cwd=repo))
    assert arch.modules == 4  # paths, models, runs (package), runs.common; not authorship/__init__.py
    assert arch.import_edges == 2  # models → paths, runs.common → models (scripts are not modules)
    assert arch.layer_violations == [] and arch.unlayered == []
    assert (arch.scripts, arch.test_functions) == (1, 1)
    assert (arch.language_literals, arch.language_literal_files) == (3, 2)


def test_architecture_finds_violations_and_unlayered_modules(repo):
    write(repo, {
        "authorship/paths.py": "from authorship import models\n",  # layer 0 importing layer 8
        "authorship/service.py": "",  # not in tools/layers.py
    })
    arch = architecture(Tree(None, cwd=repo))
    assert any("authorship.paths (layer 0) imports authorship.models" in v for v in arch.layer_violations)
    assert arch.unlayered == ["authorship.service"]


def test_report_of_this_repository_has_no_problems():
    text = report("HEAD", None, ["tools"])
    assert "### Footprint" in text and "### Architecture" in text
    assert "Problems at the end of the range" not in text


def test_lock_filter_drops_whole_entries():
    from tools.lock_filter import drop

    lock = (
        "numpy==2.0.2 \\\n    --hash=sha256:aa \\\n    --hash=sha256:bb\n    # via pandas\n"
        "torch==2.11.0 \\\n    --hash=sha256:cc\n    # via\n    #   spacy\n"
        "uk-core-news-trf @ https://x/uk.whl#sha256=dd \\\n    --hash=sha256:dd\n"
    )
    assert drop(lock, {"torch"}) == (
        "numpy==2.0.2 \\\n    --hash=sha256:aa \\\n    --hash=sha256:bb\n    # via pandas\n"
        "uk-core-news-trf @ https://x/uk.whl#sha256=dd \\\n    --hash=sha256:dd\n"
    )
    assert "uk-core" not in drop(lock, {"uk_core_news_trf"})


def test_compare_runs_counts_changed_predictions():
    import pandas as pd

    from tools.compare_runs import compare

    rows = [("uk", "a", "x", "a"), ("uk", "b", "y", "b"), ("uk", "a", "z", "b"), ("en", "c", "w", "c")]
    base = {"mode": "cross_book", "length": 100, "fold": None, "round": 1}
    old = pd.DataFrame([{**base, "language": lang, "author": a, "text_sha256": h, "predicted": p} for lang, a, h, p in rows])
    new = old.assign(predicted=["a", "a", "a", "c"])  # uk: chunk y now wrong, chunk z now right
    got = compare(old, new).set_index("language")
    assert got.loc["uk", "changed"] == 2
    assert (got.loc["uk", "right_only_before"], got.loc["uk", "right_only_now"]) == (1, 1)
    assert got.loc["uk", "accuracy_before"] == got.loc["uk", "accuracy_now"] == 2 / 3
    assert got.loc["en", "changed"] == 0 and got.loc["en", "mcnemar_p"] == 1.0
