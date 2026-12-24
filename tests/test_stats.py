import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from authorship import stats


def test_holm():
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(stats.holm([0.5, 0.9]), [1.0, 1.0])


def test_boot_p():
    assert stats.boot_p(np.array([0.1, 0.2, 0.3])) == 0.0
    assert stats.boot_p(np.array([-1.0, 1.0])) == 1.0


def test_wilcoxon_without_differences():
    assert stats.wilcoxon_over_lengths(np.zeros(5)) == 1.0


@pytest.mark.parametrize(
    ("gap_lo", "expected"),
    [
        ([0.1, -0.01, 0.02, 0.0], 400),  # a later length is still significantly below the longest
        ([0.1, -0.01, -0.02, 0.0], 200),
        ([0.1, 0.1, 0.1, 0.1], 400),
    ],
)
def test_plateau_length(gap_lo, expected):
    s = pd.DataFrame({"length": [300, 100, 200, 400], "gap_lo": [gap_lo[2], gap_lo[0], gap_lo[1], gap_lo[3]]})
    assert stats.plateau_length(s) == expected


def _predictions(n_books: int = 4, per_book: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for author in ("x", "y", "z"):
        for b in range(n_books):
            for _ in range(per_book):
                wrong = rng.random() < 0.3
                rows.append({"book": f"{author}{b}", "author": author, "pred_a": "x" if wrong else author,
                             "pred_b": author if rng.random() < 0.8 else "y"})
    return pd.DataFrame(rows)


def test_bootstrap_point_estimates_and_reproducibility():
    g = _predictions()
    out = stats.bootstrap_group(g, ["pred_a", "pred_b"], "book", 200, ("m", "en", 100))
    acc0, f10, acc, f1 = out["pred_a"]
    assert acc0 == pytest.approx((g["pred_a"] == g["author"]).mean())
    assert f10 == pytest.approx(f1_score(g["author"], g["pred_a"], labels=["x", "y", "z"], average="macro"))
    assert acc.shape == f1.shape == (200,)
    assert 0 <= acc.min() <= acc0 <= acc.max() <= 1
    again = stats.bootstrap_group(g, ["pred_a", "pred_b"], "book", 200, ("m", "en", 100))
    np.testing.assert_array_equal(again["pred_a"][2], acc)


def test_compare_counts_mcnemar_discordant_pairs():
    g = _predictions().assign(mode="within_book", language="en", length=100)
    per_length, overall = stats.compare(g, "a", "b", "book", 100)
    hit_a, hit_b = g["pred_a"] == g["author"], g["pred_b"] == g["author"]
    row = per_length.iloc[0]
    assert row["only_a_correct"] == int((hit_a & ~hit_b).sum())
    assert row["only_b_correct"] == int((~hit_a & hit_b).sum())
    assert 0 <= row["mcnemar_p_holm"] <= 1
    assert set(overall["metric"]) == {"accuracy", "macro_f1"}


def test_friedman_nemenyi_ranks_the_best_setting_first():
    rng = np.random.default_rng(0)
    scores = np.column_stack([rng.uniform(0.8, 0.9, 30), rng.uniform(0.5, 0.6, 30), rng.uniform(0.6, 0.7, 30)])
    test, pairs = stats.friedman_nemenyi(scores, ["best", "worst", "middle"])
    assert test["mean_rank"] == {"best": 1.0, "worst": 3.0, "middle": 2.0}
    assert test["friedman_p"] < 1e-6
    assert pairs.set_index(["a", "b"]).loc[("best", "worst"), "significant"]


def test_join_predictions_requires_the_same_test_chunks():
    base = pd.DataFrame({
        "mode": ["within_book"] * 2, "language": ["en"] * 2, "length": [100] * 2, "split": [0, 0],
        "text_sha256": ["h1", "h2"], "book": ["b", "b"], "author": ["x", "y"], "predicted": ["x", "x"],
    })
    joined = stats.join_predictions({"a": base, "b": base.assign(predicted=["x", "y"])})
    assert joined[["pred_a", "pred_b"]].values.tolist() == [["x", "x"], ["x", "y"]]
    with pytest.raises(SystemExit, match="test chunks differ"):
        stats.join_predictions({"a": base, "b": base.assign(text_sha256=["h1", "h3"])})


def test_length_groups_and_the_success_criterion():
    """The hybrid is stream b, better than a on the short lengths and equal to it on the long ones."""
    g = pd.concat([_predictions(seed=length).assign(mode="cross_book", language="uk", length=length)
                   for length in (100, 450, 1500)], ignore_index=True)
    long = g["length"] == 1500
    g["pred_h"] = g["pred_b"].where(~long, g["pred_a"])
    g["pred_b"] = g["pred_h"]
    g.loc[~long, "pred_a"] = "x"
    groups = stats.length_groups(g, ["a", "b"], "h", "book", 100).set_index(["lengths", "stream"])
    assert groups.index.tolist() == [("100-450", "a"), ("100-450", "b"), ("1500-3000", "a"), ("1500-3000", "b")]
    short = g[~long]
    row = groups.loc[("100-450", "a")]
    assert row["n_test"] == len(short)
    assert row["macro_f1_hybrid"] == pytest.approx(
        f1_score(short["author"], short["pred_h"], labels=["x", "y", "z"], average="macro"))
    either = (short["pred_a"] == short["author"]) | (short["pred_b"] == short["author"])
    assert row["oracle_accuracy"] == pytest.approx(either.mean())
    assert row["macro_f1_diff_lo"] <= row["macro_f1_diff"] <= row["macro_f1_diff_hi"]

    groups = groups.reset_index()
    assert stats.success(groups) == {"cross_book/uk": False}  # never above stream b
    assert stats.success(groups[groups["stream"] == "a"]) == {"cross_book/uk": True}
    assert stats.success(groups[groups["stream"] == "a"].assign(macro_f1_diff=[0.1, -0.01])) == {"cross_book/uk": False}
