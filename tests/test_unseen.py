"""Collecting columns, the look-up in the training corpus, and the comparison of read and unseen texts."""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from bs4 import BeautifulSoup
from synthetic import WORDS, write_corpus

from authorship import cache, config, paths, stats
from authorship.corpus import columns, kobza
from authorship.extractors import registry
from authorship.preprocessing.chunks import build_samples, text_key
from authorship.runs import unseen

CONFIG = paths.CONFIGS_DIR / "unseen" / "columns.yaml"


def soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def page(node: int, published: str, title: str = "") -> columns.Page:
    return columns.Page("a", str(node), f"https://zbruc.eu/node/{node}", title or f"Title {node}", published)


# --- the sites -------------------------------------------------------------


def test_zbruc_archive_lists_only_the_authors_own_texts():
    item = (
        '<div class="post-item"><a href="/node/{0}"><div class="item-title">T{0}</div></a><div class="item-author">{1}</div>'
        '<span property="dc:date" content="2026-10-15T20:11:00+03:00">15.10.26</span></div>'
    )
    html = item.format(1, "Тарас Прохасько") + item.format(2, "Хтось Інший")
    (found,) = columns.SITES["zbruc.eu"].entries(soup(html), "prokhasko", "Тарас Прохасько")
    assert found == columns.Page("prokhasko", "1", "https://zbruc.eu/node/1", "T1", "2026-10-15")


def test_tyzhden_archive_reads_ukrainian_dates_and_skips_coauthored_texts():
    item = (
        '<div class="news-item post{0}"><a href="https://tyzhden.ua/t{0}/"><time>8 Травня, 2026</time><h3>T</h3></a>'
        '<div class="auth"><span>{1}</span></div></div>'
    )
    html = item.format(7, "Юрій Макаров") + item.format(8, "Євген Степаненко Юрій Макаров")
    (found,) = columns.SITES["tyzhden.ua"].entries(soup(html), "makarov", "Юрій Макаров")
    assert (found.id, found.published) == ("7", "2026-05-08")


def test_clean_keeps_the_authors_paragraphs_in_one_typography():
    long_quote = "«" + "слово " * 20 + "кінець»"
    html = f"""<div><p>Він п’є «каву» – і&nbsp;мовчить.</p><p> </p><p><img src="x"/>Підпис</p>
        <blockquote><p>Чужі слова.</p></blockquote><p>{long_quote}</p>
        <p>рядок<br/>рядок<br/>рядок<br/>рядок</p><p>Это был чужой вы вы ы текст.</p><p>О<em>ста</em>нній.</p>
        <p>знимка Тараса Прохаська</p><p><em>Есей написаний у рамках <b>проєкту</b>.</em></p></div>"""
    assert columns.clean(soup(html).div) == "Він п'є \"каву\" — і мовчить.\nОстанній.\n"


@pytest.mark.parametrize("html, conversation", [
    ("<p><strong>І. Ц.:</strong> Чому?</p><p><strong>В. П.:</strong> Бо.</p><p><strong>І. Ц.:</strong> Так?</p>", True),
    ("<p>— Чому?</p><p>— Бо.</p><p><em>Розмовляв <strong>Іван Іваненко</strong></em></p>", True),
    ("<p>— Чому?</p><p>— Бо.</p><p>Ми довго розмовляли.</p>", False),
])
def test_interviews_are_recognized(html, conversation):
    assert columns.is_conversation(soup(f"<div>{html}</div>").div) is conversation


@pytest.mark.parametrize("url, site", [
    ("http://zbruc.eu/node/1", "zbruc.eu"), ("https://example.com/", "zbruc.eu"), ("https://example.com/", "example.com"),
    ("https://zbruc.eu.example.com/", "zbruc.eu"),
])
def test_only_the_listed_sites_are_fetched(tmp_path, url, site):
    with pytest.raises(ValueError, match="refused"):
        columns.fetch(url, site, tmp_path / "page.html")


# --- the two periods --------------------------------------------------------


def test_select_takes_as_many_read_as_unseen_texts_the_newest_first():
    pages = [page(9, "2026-02-01"), page(8, "2026-01-01"), page(7, "2025-06-01", "Again"), page(6, "2024-12-01"),
             page(5, "2024-04-01"), page(4, "2024-03-01"), page(3, "2023-01-01", "Again"), page(2, "2022-01-01")]
    known = {f"zbruc.eu/node/{n}" for n in (6, 4, 3, 2)}
    chosen = columns.select(pages, known, "2025-05-30", "2024-04-30", 80)
    # 7 and 3 share a title, 6 is between the periods, 5 is not in the training corpus
    assert [p.id for p in chosen["read"]] == ["4", "2"]
    assert [p.id for p in chosen["unseen"]] == ["9", "8"]
    assert [p.id for p in columns.select(pages, known, "2025-05-30", "2024-04-30", 1)["unseen"]] == ["9"]


@pytest.mark.parametrize("url", [
    "http://www.zbruc.eu/node/5?theme=zbruc", "https://zbruc.eu/node/5/", "https://m.zbruc.eu/node/5#top",
])
def test_copies_of_a_page_have_one_key(url):
    assert kobza.key(url) == "zbruc.eu/node/5"


def test_texts_of_an_earlier_choice_of_authors_are_removed(tmp_path):
    for name in ("read/a/1.txt", "read/b/2.txt"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text("text", encoding="utf-8")
    columns.remove_others([{"path": "read/a/1.txt"}], tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.txt")] == ["read/a/1.txt"]


def test_changed_texts_are_an_error(tmp_path):
    (tmp_path / "a.txt").write_text("text", encoding="utf-8")
    manifest = {"texts": [{"path": "a.txt", "sha256": text_key("text")}]}
    columns.check_texts(manifest, tmp_path)
    (tmp_path / "a.txt").write_text("other", encoding="utf-8")
    with pytest.raises(RuntimeError, match="collect"):
        columns.check_texts(manifest, tmp_path)


def test_the_committed_config():
    settings, _ = config.load_config(CONFIG, config.UnseenConfig)
    assert settings.published_after == date(2025, 5, 30)
    assert set(settings.sets["zbruch"].authors) == {k for k, a in settings.authors.items() if a.site == "zbruc.eu"}


def test_a_set_may_only_name_known_authors(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(CONFIG.read_text(encoding="utf-8").replace("sodomora]", "nobody]"), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown author nobody"):
        config.load_config(path, config.UnseenConfig)


# --- the comparison ---------------------------------------------------------


def predictions(n: int, right_a: float, right_b: float) -> pd.DataFrame:
    """``n`` one-chunk texts per author; methods a and b are right on these shares."""
    rows = []
    for author, other in (("x", "y"), ("y", "x")):
        for i in range(n):
            rows.append({"author": author, "book": f"{author}{i}", "pred_a": author if i < right_a * n else other,
                         "pred_b": author if i < right_b * n else other})
    return pd.DataFrame(rows)


def test_margins_find_a_margin_that_is_gone_on_unseen_texts():
    table = stats.margins({"read": predictions(200, 0.6, 0.9), "unseen": predictions(200, 0.6, 0.6)}, (("a", "b"),), 500)
    row = table[table["metric"] == "accuracy"].iloc[0]
    assert row["read_margin"] == pytest.approx(0.3) and row["unseen_margin"] == pytest.approx(0)
    assert row["change"] == pytest.approx(-0.3) and row["change_hi"] < 0 and row["change_p"] < 0.05


def test_margins_do_not_find_a_change_where_there_is_none():
    table = stats.margins({"read": predictions(200, 0.6, 0.8), "unseen": predictions(200, 0.6, 0.8)}, (("a", "b"),), 500)
    row = table[table["metric"] == "accuracy"].iloc[0]
    assert row["change"] == pytest.approx(0) and row["change_lo"] < 0 < row["change_hi"]


def test_run_tests_every_stream_on_whole_held_out_texts(tmp_path, results_dirs, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "COLUMNS_DIR", tmp_path / "columns")
    monkeypatch.setattr(paths, "COLUMNS_MANIFEST", tmp_path / "columns_manifest.json")
    monkeypatch.setattr(paths, "UNSEEN_DIR", results_dirs / "unseen")
    authors = {"ames": 6, "brook": 6}
    entries = []
    for period in columns.PERIODS:
        root = write_corpus(tmp_path / "columns" / period, authors)
        entries += [{"path": p.relative_to(tmp_path / "columns").as_posix(), "sha256": text_key(p.read_text(encoding="utf-8"))}
                    for p in sorted(root.rglob("*.txt"))]
    columns.write_manifest(entries, {})
    settings = config.UnseenConfig.model_validate({
        "script": "unseen", "authors": {a: {"name": a, "site": "zbruc.eu", "archive": "1"} for a in authors},
        "published_after": "2025-05-30", "read_until": "2024-04-30", "read_since": "2020-01-01",
        "sets": {"both": {"authors": list(authors), "chunks_per_author": 12}}, "lengths": [100],
    })
    samples = [s for p in columns.PERIODS for s in build_samples(tmp_path / "columns" / p, set(authors), 100, cap=12)]
    vectors = pd.DataFrame([[s.text.lower().split().count(w) for w in WORDS] for s in samples], dtype=float,
                           columns=[f"W{i}" for i in range(len(WORDS))],
                           index=pd.Index([text_key(s.text) for s in samples], name="text_sha256"))
    for name in ("stylometrix", "neural"):
        spec = registry.ExtractorSpec("uk", {"extractor": name}, tuple({"code": c} for c in vectors.columns))
        cache.save_vector_store(spec, vectors[~vectors.index.duplicated()])
        monkeypatch.setitem(registry.EXTRACTORS, name, registry.Entry(lambda *a, s=spec: s, registry.EXTRACTORS[name].make, ("uk",)))
    monkeypatch.setattr(cache, "fill", lambda *a: None)
    monkeypatch.setattr(unseen, "N_BOOT", 50)

    args = argparse.Namespace(workers=1, device="cpu", mlflow=False)
    assert unseen.run(settings, args, {"script": "unseen"}) == 0
    out = results_dirs / "unseen" / "both"
    table = pd.read_csv(out / "predictions.csv")
    assert (table.groupby(["period", "book", "author"])["round"].nunique() == 1).all()
    assert table.groupby("period").size().to_dict() == {"read": 24, "unseen": 24}
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["method"]) == set(unseen.STREAMS)
    assert np.isfinite(pd.read_csv(out / "margins.csv")["change"]).all()
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["settings"]["set"] == "both"


@pytest.mark.slow
@pytest.mark.parametrize("group", ["all", "zbruch"])
def test_committed_tables_follow_from_the_committed_predictions(group):
    """The texts are not in the repository, but the numbers can be recomputed from the predictions."""
    folder = paths.UNSEEN_DIR / group
    table = pd.read_csv(folder / "predictions.csv")
    periods = {p: table[table["period"] == p] for p in columns.PERIODS}
    pd.testing.assert_frame_equal(stats.period_summary(table, list(unseen.STREAMS), stats.N_BOOT), pd.read_csv(folder / "summary.csv"))
    pd.testing.assert_frame_equal(stats.margins(periods, unseen.MARGINS, stats.N_BOOT), pd.read_csv(folder / "margins.csv"))


@pytest.mark.slow
def test_the_committed_manifest_keeps_the_periods_apart():
    manifest = columns.load_manifest()
    settings, _ = config.load_config(CONFIG, config.UnseenConfig)
    counts = pd.DataFrame(manifest["texts"]).groupby(["author", "period"]).size().unstack()
    assert set(counts.index) == set(settings.authors)
    for text in manifest["texts"]:
        if text["period"] == "read":
            assert text["published"] <= settings.read_until.isoformat() and text["in_training_corpus"]
        else:
            assert text["published"] > settings.published_after.isoformat() and not text["in_training_corpus"]
