from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl
import pytest

from tessa import Config, Run
from tessa.analysis import AnalysisContext, prepare_xy, run_analyses
from tessa.analysis.base import Rows


def _toy_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "f2": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0],
            "class": ["A", "A", "A", "B", "B", "B"],
            "extra": ["x", "y", "x", "y", "x", "y"],
        }
    )


def test_filter_by_dict():
    ctx = AnalysisContext(
        df=_toy_df(),
        cfg=Config(),
        target_col="class",
        label_filter={"class": ["A"]},
    )
    out = ctx.filtered()
    assert out.height == 3


def test_prepare_xy_drops_target_and_strings():
    ctx = AnalysisContext(df=_toy_df(), cfg=Config(), target_col="class")
    prep = prepare_xy(ctx)
    assert prep.feature_cols == ["f1", "f2"]
    assert prep.class_names == ["A", "B"]
    assert len(prep.y) == 6


def test_run_analyses_topo_order():
    log: list[str] = []

    @dataclass
    class A:
        name: str = "a"
        requires: tuple = ()

        def run(self, ctx):
            log.append(self.name)
            return 1

    @dataclass
    class B:
        name: str = "b"
        requires: tuple = ("a",)

        def run(self, ctx):
            log.append(self.name)
            return 2

    ctx = AnalysisContext(df=_toy_df(), cfg=Config(), target_col="class")
    run_analyses([B(), A()], ctx)
    assert log == ["a", "b"]
    assert ctx.results == {"a": 1, "b": 2}


# ── what a row is ───────────────────────────────────────────────────────────


def _rows(**columns) -> Rows:
    return Rows.of(pl.DataFrame(columns), Config())


def test_a_table_knows_what_its_rows_are():
    weeks = [datetime(2024, 1, 1) + timedelta(weeks=i) for i in range(4)]
    odd = [datetime(2024, 1, d) for d in (1, 2, 9, 30)]
    ids, assets = ["a", "b", "c", "d"], ["A1"] * 4

    events = _rows(event_id=ids, asset_id=assets, event_start=odd)
    assert events.independent and events.over_time is False
    grid = _rows(event_id=ids, asset_id=assets, event_start=weeks)
    assert grid.independent and grid.over_time and grid.series == "asset_id"
    windows = _rows(event_id=["a", "a", "b", "b"], asset_id=assets, timestamp=weeks)
    assert not windows.independent and windows.over_time and windows.series == "event_id"
    bare = _rows(x=[1.0, 2.0])
    assert bare.independent and bare.over_time is None and bare.series is None


def test_a_regular_grid_is_judged_per_asset_and_may_have_gaps():
    weeks = [datetime(2024, 1, 1) + timedelta(weeks=i) for i in (0, 1, 2, 5, 6)]
    table = {"event_id": [f"{a}{i}" for a in "xy" for i in range(5)], "event_start": weeks * 2}
    assert _rows(asset_id=["x"] * 5 + ["y"] * 5, **table).over_time


def test_a_skipped_analysis_says_why():
    table = pl.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "event_start": [datetime(2024, 1, d) for d in (1, 2, 9)],
            "x": [1.0, 2.0, 3.0],
        }
    )
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="one row per event"):
        Run(table).changepoint()
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="requires labels"):
        Run(table).separability()
