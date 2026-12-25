"""Hiding the topic of a text, choosing training texts by likeness, and the run on synthetic columns."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from synthetic import WORDS, write_corpus

from authorship import cache, config, models, paths, stats
from authorship.corpus import columns
from authorship.extractors import registry
from authorship.preprocessing.chunks import text_key
from authorship.preprocessing.masking import content_lemmas, grammar_text, mask_topic
from authorship.runs import topics

CONFIG = paths.CONFIGS_DIR / "topics" / "columns.yaml"
SENTENCE = "У великій хаті Марії 1991 року не було нікого, окрім кота."


# --- views of a text ---------------------------------------------------------


def test_masking_keeps_function_words_endings_and_punctuation():
    assert mask_topic(SENTENCE) == "У *ій *ті # 0 *ку не *ло нікого, окрім *та."


def test_two_topics_in_the_same_construction_look_the_same_when_masked():
    assert mask_topic("Він читав книгу в школі.") == mask_topic("Він купував вагу в холі.")


def test_grammar_text_shows_case_and_number_but_no_content_word():
    tags = grammar_text(SENTENCE).split()
    assert tags[0] == "у" and tags[-1] == "."
    assert any(t.startswith("NOUN.") for t in tags)
    assert not {"великій", "хаті", "кота", "марії"} & set(tags)


def test_content_lemmas_leave_out_function_words_and_numbers():
    found = content_lemmas(SENTENCE)
    assert {"великий", "хата", "марія"} <= set(found)
    assert not {"у", "не", "окрім", "1991"} & set(found)


def test_likeness_sees_the_topic_through_the_endings():
    war = ["Армія веде війну проти ворога.", "Ворог відступив, війна триває, армії важко."]
    home = ["Бабуся варить борщ у хаті.", "У бабусі в хаті пахне борщем."]
    alike = topics.likeness(war + home)
    assert alike[0, 1] > 2 * alike[0, 2:].max() and alike[2, 3] > 2 * alike[2, :2].max()


# --- choosing the training texts ---------------------------------------------


def test_training_rows_are_disjoint_thirds_without_the_test_text():
    authors = np.repeat(["a", "b"], 13)
    alike = np.random.default_rng(0).random((26, 26))
    rows = topics.training_rows(3, authors, alike, 12, ("x",))
    for author, part in rows.items():
        assert {len(r) for r in part.values()} == {4}
        assert (authors[np.concatenate(list(part.values()))] == author).all()
        assert not set(part["nearest"]) & set(part["farthest"])
        assert alike[3, part["nearest"]].min() >= alike[3, part["farthest"]].max()
        assert 3 not in np.concatenate(list(part.values()))
    again = topics.training_rows(3, authors, alike, 12, ("x",))
    assert all((again[a][k] == rows[a][k]).all() for a in rows for k in rows[a])


def test_too_few_texts_for_the_pool_are_an_error():
    with pytest.raises(ValueError, match="pool"):
        topics.training_rows(0, np.array(["a"] * 6), np.eye(6), 6, ())


def test_counted_tfidf_is_the_char_svm():
    rng = np.random.default_rng(1)
    texts = np.array([" ".join(rng.choice(WORDS, 40)) for _ in range(30)], dtype=object)
    y = np.array(["a", "b", "c"] * 10)
    counts = CountVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False).fit_transform(texts)
    train, test = np.arange(20), np.arange(20, 30)
    usual = models.METHODS["char_svm"].make().fit(texts[train], y[train]).decision_function(texts[test])
    counted = topics.METHODS["char_svm"][0]().fit(counts[train], y[train]).decision_function(counts[test])
    np.testing.assert_allclose(counted, usual)


def test_the_masked_method_sees_no_stems_and_only_ukrainian():
    model = models.METHODS["char_svm_masked"].make()
    model.fit(["Він читав книгу в школі."] * 2 + ["Чи читала вона книгу?"] * 2, ["a", "a", "b", "b"])
    grams = model[0].get_feature_names_out()
    assert "чит" not in grams and "ниг" not in grams and "*гу" in grams
    with pytest.raises(ValueError, match="one language"):
        config.BaselinesConfig(script="baselines.py", methods=["char_svm_masked"])
    assert config.BaselinesConfig(script="baselines.py", only="uk", methods=["char_svm_masked"])


# --- configuration and tables --------------------------------------------------


def test_the_committed_config():
    settings, _ = config.load_config(CONFIG, config.TopicsConfig)
    assert settings.pool == 45 and len(settings.topics) == 3


def test_the_check_config_uses_known_methods():
    settings, _ = config.load_config(CONFIG.with_name("neural_likeness.yaml"), config.TopicsConfig)
    assert set(settings.methods) <= set(topics.METHODS) and settings.likeness == "neural"


def test_the_pool_has_to_split_into_thirds():
    with pytest.raises(ValueError, match="multiple of 3"):
        config.TopicsConfig(script="topics", lengths=[100], pool=10, topics={"a": "x", "b": "y"})


def test_topic_counts_give_every_text_one_topic():
    texts = pd.DataFrame({"author": ["a", "a", "b"], "text": ["Війна і армія.", "Борщ у хаті.", "Армія, армія, хата."]})
    found = topics.topic_counts(texts, {"war": "війна армія", "home": "борщ хата"})
    assert found.loc["a"].to_dict() == {"war": 1, "home": 1}
    assert found.loc["b"].to_dict() == {"war": 1, "home": 0}


def test_contrasts_are_paired_differences():
    truth = np.array(["a", "b"] * 20)
    table = pd.DataFrame({"author": truth, "book": np.arange(40).astype(str), "pred_x": truth,
                          "pred_y": np.where(np.arange(40) < 10, "a", truth)})
    row = stats.contrasts(table, {"d": {"x": 1, "y": -1}, "same": {"x": 1}}, 200).set_index("name")
    assert row.at["d", "accuracy"] == pytest.approx(5 / 40)
    assert row.at["d", "accuracy_lo"] >= 0 and row.at["same", "accuracy"] == 1


@pytest.fixture
def synthetic_columns(tmp_path, results_dirs, monkeypatch):
    """Two authors with six columns in each period, and vectors that count words."""
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "COLUMNS_DIR", tmp_path / "columns")
    monkeypatch.setattr(paths, "COLUMNS_MANIFEST", tmp_path / "columns_manifest.json")
    monkeypatch.setattr(paths, "TOPICS_DIR", results_dirs / "topics")
    entries = []
    for period in columns.PERIODS:
        root = write_corpus(tmp_path / "columns" / period, {"ames": 6, "brook": 6})
        for p in sorted(root.rglob("*.txt")):  # the same book numbers in both periods, so other names
            new = p.with_name(f"{period}{p.name}")
            new.write_text(f"{period} {p.read_text(encoding='utf-8')}", encoding="utf-8")
            p.unlink()
            entries.append({"path": new.relative_to(tmp_path / "columns").as_posix(),
                            "sha256": text_key(new.read_text(encoding="utf-8"))})
    columns.write_manifest(entries, {})
    codes = [f"W{i}" for i in range(len(WORDS))]
    for name in ("stylometrix", "neural"):
        spec = registry.ExtractorSpec("uk", {"extractor": name}, tuple({"code": c} for c in codes))
        monkeypatch.setitem(registry.EXTRACTORS, name, registry.Entry(lambda *a, s=spec: s, lambda s, d: s, ("uk",)))

    def fill(spec, samples, workers):
        vectors = pd.DataFrame([[s.text.lower().split().count(w) for w in WORDS] for s in samples], dtype=float,
                               columns=codes, index=pd.Index([text_key(s.text) for s in samples], name="text_sha256"))
        cache.save_vector_store(spec, vectors[~vectors.index.duplicated()])

    monkeypatch.setattr(cache, "fill", fill)
    monkeypatch.setattr(topics, "N_BOOT", 50)


def test_an_unknown_method_is_an_error(synthetic_columns):
    settings = config.TopicsConfig(script="topics", lengths=[100], pool=9, methods=["nothing"])
    with pytest.raises(SystemExit, match="unknown method"):
        topics.run(settings, argparse.Namespace(workers=1, device="cpu", mlflow=False), {})


def test_run_with_another_likeness_and_fewer_methods(results_dirs, synthetic_columns):
    settings = config.TopicsConfig(script="topics", lengths=[100], pool=9, likeness="neural", methods=["neural", "char_svm"])
    assert topics.run(settings, argparse.Namespace(workers=1, device="cpu", mlflow=False), {}) == 0
    out = results_dirs / "topics" / "neural"
    assert set(pd.read_csv(out / "losses.csv")["method"]) == {"neural", "char_svm"}
    assert list(pd.read_csv(out / "comparisons.csv")["comparison"]) == ["loss: neural - char_svm"]


def test_run_tests_every_text_under_every_condition(results_dirs, synthetic_columns):
    settings = config.TopicsConfig(script="topics", lengths=[100], pool=9)
    args = argparse.Namespace(workers=1, device="cpu", mlflow=False)
    assert topics.run(settings, args, {"script": "topics"}) == 0
    out = results_dirs / "topics" / "words"
    table = pd.read_csv(out / "predictions.csv")
    assert len(table) == 24 and table["book"].is_unique
    assert (table["likeness_own_known"] >= table["likeness_own_new"]).all()
    assert (table["likeness_others_misleading"] >= table["likeness_others_random"]).all()
    assert (table["closest_misleading"] != table["author"]).all()
    accuracy = pd.read_csv(out / "accuracy.csv")
    assert len(accuracy) == len(topics.CONDITIONS) * len(topics.METHODS)
    assert set(pd.read_csv(out / "comparisons.csv")["comparison"]) == set(topics.COMPARISONS)
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["settings"]["conditions"]["new"] == ["farthest", "random"]


@pytest.mark.slow
@pytest.mark.parametrize("likeness", ["words", "neural"])
def test_committed_tables_follow_from_the_committed_predictions(likeness):
    """The texts are not in the repository, but the numbers can be recomputed from the predictions."""
    folder = paths.TOPICS_DIR / likeness
    for name, table in topics.tables(pd.read_csv(folder / "predictions.csv"), stats.N_BOOT).items():
        pd.testing.assert_frame_equal(table.reset_index(drop=True), pd.read_csv(folder / name))
