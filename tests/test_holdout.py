"""`holdout_test`: does what was learned carry over to assets never explored?"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from tessa.analysis import AnalysisContext, NullPolicy, SeparabilityTest, holdout_test
from tessa.config import Config


def _frame(assets, high="fault", windows=1, per_class=6, seed=0) -> pl.DataFrame:
    """`level` is high for one class and low for the other."""
    rng = np.random.default_rng(seed)
    rows = []
    for asset in assets:
        for i in range(2 * per_class):
            label = ["fault", "normal"][i % 2]
            level = (5.0 if label == high else 0.0) + rng.normal()
            for _ in range(windows):
                rows.append(
                    {
                        "event_id": f"{asset}_{i}",
                        "asset_id": asset,
                        "class": label,
                        "level": level + rng.normal(0, 0.01),
                        "noise": rng.normal(),
                    }
                )
    return pl.DataFrame(rows)


def _ctx(df: pl.DataFrame) -> AnalysisContext:
    return AnalysisContext(df=df, cfg=Config(data_root="."), target_col="class")


def test_a_difference_that_carries_over_is_confirmed():
    out = holdout_test(_ctx(_frame(["A1", "A2"])), _frame(["A3"], seed=1))
    assert out["verdict"] == "confirmed" and out["balanced_accuracy"] > 0.9
    assert out["n_training_rows"] == 24 and out["n_events_scored"] == 12


def test_a_reversed_difference_is_not_confirmed():
    """Cross-validating inside the holdout refits on it, and calls this separable."""
    reversed_holdout = _frame(["A3", "A4"], high="normal", seed=1)
    inside = SeparabilityTest(n_permutations=50).run(_ctx(reversed_holdout))["summary"].iloc[0]
    assert inside["verdict"] == "separable"

    out = holdout_test(_ctx(_frame(["A1", "A2"])), reversed_holdout)
    assert out["verdict"] == "not confirmed" and out["balanced_accuracy"] < 0.1


def test_windows_of_one_event_count_as_one_observation():
    """Two events cannot be significant, however many windows they are cut into."""
    out = holdout_test(_ctx(_frame(["A1", "A2"])), _frame(["A3"], per_class=1, windows=50, seed=1))
    assert out["balanced_accuracy"] == 1.0 and out["n_events_scored"] == 2
    assert out["verdict"] == "not confirmed"


@pytest.mark.parametrize("policy, skipped", [("auto", 1), ("drop_rows", 3)])
def test_rows_that_cannot_be_scored_are_counted(policy, skipped):
    holdout = _frame(["A3"], seed=1)
    nulls = holdout.with_columns(
        level=pl.when(pl.int_range(pl.len()) < 2).then(None).otherwise("level")
    )
    unseen_class = holdout.head(1).with_columns(pl.lit("other").alias("class"))
    ctx = _ctx(_frame(["A1", "A2"]))
    ctx.null_policy = NullPolicy(policy)
    out = holdout_test(ctx, pl.concat([nulls, unseen_class]))
    assert out["n_rows_skipped"] == skipped and out["n_events_scored"] == 13 - skipped


def test_unusable_holdouts_are_refused():
    ctx = _ctx(_frame(["A1", "A2"]))
    with pytest.raises(ValueError, match="noise"):
        holdout_test(ctx, _frame(["A3"]).drop("noise"))
    with pytest.raises(ValueError, match="at least 2 classes"):
        holdout_test(ctx, _frame(["A3"]).filter(pl.col("class") == "fault"))
