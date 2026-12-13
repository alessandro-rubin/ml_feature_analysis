"""What each analysis does about missing values, and that it says so."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from tessa import Config, Run
from tessa.analysis import AnalysisContext, NullPolicy, prepare_xy
from tessa.run import _ANALYSES

pytestmark = [pytest.mark.filterwarnings("ignore"), pytest.mark.usefixtures("one_process")]

FAST = {"rf_params": {"n_estimators": 20, "n_jobs": 1, "random_state": 0}}
PARAMS = {
    "separability": {"n_permutations": 19, "n_repeats": 2, **FAST},
    "importance": {"permutation_repeats": 2, **FAST},
    "importance_stability": {"n_bootstrap": 3, **FAST},
    "cv_classifier": FAST,
    "classifier": {"run_lgb": False, "run_xgb": False, **FAST},
    "pu_learning": {"positive_label": "fault", "n_iterations": 3, **FAST},
    "clustering": {"k_range": (2, 5)},
    "cluster_validation": {"n_permutations": 20},
}


def _fleet(assets: int = 10, events: int = 8, seed: int = 0) -> pl.DataFrame:
    """Every asset lacks one of the sensors, so no row is complete. ``temp`` is the signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(assets):
        for e in range(events):
            fault = e % 2 == 0
            row = {
                "event_id": f"e{a}_{e}",
                "asset_id": f"A{a}",
                "class": "fault" if fault else "normal",
                "temp": rng.normal(4.0 if fault else 0.0),
                **{f"s{i}": rng.normal() for i in range(3)},
            }
            rows.append(row | {f"s{a % 3}": None})
    return pl.DataFrame(rows, infer_schema_length=None)


def _ctx(df: pl.DataFrame, policy="auto") -> AnalysisContext:
    return AnalysisContext(df, Config(data_root="."), "class", null_policy=NullPolicy(policy))


@pytest.mark.parametrize(
    "name", sorted(n for n, a in _ANALYSES.items() if getattr(a, "needs_rows", "") != "over_time")
)
def test_every_analysis_works_though_no_row_is_complete(name):
    """Dropping incomplete rows left none, and the errors spoke of something else."""
    df = _fleet()
    result = Run(df, "class", Config(data_root=".")).run(name, **PARAMS.get(name, {}))
    said = result.scalars
    declared = getattr(_ANALYSES[name], "nulls", "complete")
    assert said["missing_strategy"] == {"complete": "largest_block"}.get(declared, declared)
    assert said["missing_values"] != "none"
    assert said["n_rows_used"] + said["n_rows_dropped"] == df.height
    if declared != "complete":
        assert said["n_rows_dropped"] == 0


def test_a_table_without_gaps_says_so():
    run = Run(_fleet().select("event_id", "asset_id", "class", "temp"), "class", Config())
    said = run.distributions().scalars
    assert said["missing_values"] == said["missing_strategy"] == "none"
    assert "features_left_out" not in said


def test_a_gap_only_counts_against_its_own_feature():
    df = _fleet()
    run = Run(df, "class", Config(data_root="."))
    pairs = run.pairwise().frames["pairs_long"].set_index("feature")
    assert pairs["n_a"]["temp"] + pairs["n_b"]["temp"] == df.height
    assert pairs["n_a"]["s0"] + pairs["n_b"]["s0"] == df["s0"].count()
    assert pairs["auc"]["temp"] > 0.95
    n = run.distributions().frames["per_feature_class"].groupby("feature")["n"].sum()
    assert n["s1"] == df["s1"].count()
    table = run.importance(**PARAMS["importance"]).frames["table"]
    assert table.index[0] == "temp" and np.isfinite(table["kw_stat"]).all()
    assert table["n_rows"]["s2"] == df["s2"].count()


def test_an_unknown_correlation_is_not_reported_as_none():
    """It used to be 0 for every pair, as if the features had nothing to do with each other."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=60)
    df = pl.DataFrame({"a": x, "b": x + rng.normal(0, 0.1, 60), "c": x, "d": x}).with_columns(
        c=pl.when(pl.int_range(60) < 30).then("c"), d=pl.when(pl.int_range(60) >= 30).then("d")
    )
    for name, frame in (("correlation_structure", "correlation"), ("mi_network", "matrix")):
        result = Run(df).run(name)
        matrix = result.frames[frame]
        assert np.isnan(matrix.loc["c", "d"]) and result.scalars["n_pairs_unknown"] == 1
        assert matrix.loc["a", "b"] > 0.9 and np.isfinite(matrix.loc["a", "c"])


def test_the_rows_are_dropped_while_they_are_few():
    df = _fleet().select("event_id", "asset_id", "class", "temp", "s0").with_row_index("i")
    few = df.with_columns(s0=pl.when(pl.col("i") > 3).then(pl.col("temp") * 0.5)).drop("i")
    prep = prepare_xy(_ctx(few))
    assert prep.report.strategy == "drop_rows" and len(prep.X) == df.height - 4
    assert "4 of 80 rows left out" in prep.report.summary()
    many = df.with_columns(s0=pl.when(pl.col("i") > 60).then(pl.col("temp") * 0.5)).drop("i")
    prep = prepare_xy(_ctx(many))
    assert prep.report.strategy == "largest_block"
    assert prep.feature_cols == ["temp"] and len(prep.X) == df.height


def test_assets_that_are_lost_are_named():
    df = _fleet().with_columns(
        pl.when(pl.col("asset_id") != "A3").then(pl.col("temp", "s0", "s1", "s2"))
    )
    said = Run(df, "class", Config()).anomaly().scalars
    assert "A3" in said["assets_left_out"] and "A3" in said["missing_values"]


def test_the_policy_can_be_chosen_for_one_analysis():
    run = Run(_fleet(), "class", Config(data_root="."))
    filled = run.run("clustering", null_policy="impute_median", k_range=(2, 4)).scalars
    assert filled["missing_strategy"] == "impute_median" and filled["n_rows_dropped"] == 0
    assert run.pairwise().scalars["missing_strategy"] == "by_feature"
    assert run.ctx.null_policy == NullPolicy("auto")
    with pytest.raises(ValueError, match="Unknown null policy 'fill'"):
        run.run("clustering", null_policy="fill")
    with pytest.raises(ValueError, match="needs complete rows"):
        run.run("clustering", null_policy="keep")


def test_an_empty_table_says_what_emptied_it():
    with pytest.raises(ValueError, match=r"each of the 80 rows misses.*s\d .*missing.*'drop_rows'"):
        prepare_xy(_ctx(_fleet(), "drop_rows"))
    with pytest.raises(ValueError, match="No row has a value in 'class'"):
        prepare_xy(_ctx(_fleet().with_columns(pl.lit(None, pl.String).alias("class"))))
    ctx = _ctx(_fleet())
    ctx.label_filter = {"class": ["other"]}
    with pytest.raises(ValueError, match="label_filter leaves none"):
        prepare_xy(ctx)


def test_the_baseline_can_be_chosen_though_rows_are_dropped():
    """It used to need a table without gaps."""
    result = Run(_fleet(), "class", Config()).anomaly(baseline_filter={"class": ["normal"]})
    mask = result.arrays["baseline_mask"]
    assert len(mask) == result.scalars["n_rows_used"] and mask.mean() == pytest.approx(0.5)


def test_results_without_gaps_do_not_depend_on_the_policy():
    df = _fleet().drop("s0", "s1", "s2").with_columns(other=pl.col("temp") ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = [
            Run(df, "class", Config(), null_policy=p)
            .importance(**PARAMS["importance"])
            .frames["table"]
            for p in ("auto", "drop_rows")
        ]
    assert tables[0].equals(tables[1])
