"""Label-free: regular windows, residuals on operating conditions, and deviations."""

from __future__ import annotations

from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from tessa import Config, Dataset, Run
from tessa.analysis.deviations import _stretches, unusual
from tessa.dataset import build, regular_windows
from tessa.dataset.regular import suggest_window
from tessa.features import FeatureRegistry, make_residual, to_period
from tessa.results import ResultStore
from tessa.results.figures import figures_for_run

START = datetime(2024, 1, 1)  # a Monday


def _smooth(rng: np.random.Generator, n: int, memory: float) -> np.ndarray:
    out = np.empty(n)
    out[0] = rng.normal()
    for i in range(1, n):
        out[i] = memory * out[i - 1] + np.sqrt(1 - memory**2) * rng.normal()
    return out


# ── a fleet whose bearings follow load and weather ───────────────────────────

ASSETS, DAYS = ["P_1", "P_2", "P_3", "P_4"], 60
HOT = ("P_2", 30, 40, 2.0)  # asset, first and last day, degrees


@pytest.fixture(scope="module")
def fleet(tmp_path_factory) -> Config:
    """Half-hourly data; on one asset the bearing runs 2 degrees hotter for ten days."""
    root, rng = tmp_path_factory.mktemp("fleet"), np.random.default_rng(0)
    n = DAYS * 48
    day = np.arange(n) / 48
    ambient = 15 + 10 * np.sin(2 * np.pi * day / 80) + 4 * np.sin(2 * np.pi * day)
    for i, asset in enumerate(ASSETS):
        load = np.clip(50 + 30 * _smooth(rng, n, 0.95), 0, 100)
        load[rng.integers(0, n - 48) :][:48] = 0.0  # a day at standstill
        own_ambient = ambient + rng.normal(0, 0.5, n)
        bearing = 20 + i + (0.3 + 0.02 * i) * load + 0.8 * own_ambient + rng.normal(0, 1, n)
        bearing = np.where(load > 0, bearing, own_ambient)
        if asset == HOT[0]:
            bearing += HOT[3] * ((day >= HOT[1]) & (day < HOT[2]))
        (root / asset).mkdir()
        pl.DataFrame(
            {
                "timestamp": [START + timedelta(minutes=30 * k) for k in range(n)],
                "load": load,
                "ambient": own_ambient,
                "bearing": bearing,
            }
        ).write_parquet(root / asset / "scada_20240101_20240331.parquet")
    return Config(data_root=root)


@pytest.fixture(scope="module")
def days(fleet):
    return build(regular_windows(fleet, "1d"), fleet)


RUNNING = pl.col("load") > 0


# ── windows ──────────────────────────────────────────────────────────────────


def test_windows_cover_the_recording_without_sharing_samples(fleet):
    table = Dataset(fleet).windows("1d")
    assert table.height == len(ASSETS) * DAYS
    assert table["class"].null_count() == table.height
    assert table["start"].dt.hour().unique().to_list() == [0]
    events = build(table, fleet)
    lengths = {lf.select(pl.len()).collect().item() for lf in list(events.values())[:5]}
    assert lengths == {48}


def test_windows_with_little_data_are_left_out_loudly(fleet):
    with pytest.warns(UserWarning, match="left out 4 of 12"):
        table = regular_windows(
            fleet, "1w", start=START, end=START + timedelta(days=16), min_coverage=0.9
        )
    assert table.height == 8
    with pytest.raises(ValueError, match="No window"):
        regular_windows(fleet, "1mo", end=START + timedelta(days=2))


@pytest.mark.parametrize(
    "days, minutes, expected", [(700, 10, "1w"), (60, 10, "1d"), (3, 1, "1h"), (0.2, 1, "10m")]
)
def test_the_suggested_window_leaves_enough_of_them(days, minutes, expected):
    recorded = {
        "first": START,
        "last": START + timedelta(days=days),
        "step": timedelta(minutes=minutes),
    }
    assert suggest_window(recorded) == expected


# ── residuals ────────────────────────────────────────────────────────────────


def test_a_residual_keeps_the_fault_and_drops_the_conditions(fleet, days):
    features = FeatureRegistry()
    fit = make_residual(
        days, fleet, "bearing", ["load", "ambient"], where=RUNNING, memory=(6,), registry=features
    )
    assert fit.explained > 0.95
    assert 0.8 < fit.typical_error < 1.3  # the noise that was put in
    table = to_period(days, fleet, aggregators=["mean"], feature_registry=features)
    raw, rest = table["bearing__mean"], table["bearing__residual__mean"]
    assert raw.std() > 5 * rest.std()
    hot = (pl.col("asset_id") == HOT[0]) & pl.col("event_start").is_between(
        START + timedelta(days=HOT[1]), START + timedelta(days=HOT[2] - 1)
    )
    shift = table.filter(hot)[rest.name].mean() - table.filter(~hot)[rest.name].mean()
    # A sixth of the record was hot, so the fit takes a little of it for normal.
    assert 0.7 * HOT[3] < shift < 1.1 * HOT[3]


def test_a_residual_is_empty_where_its_condition_fails(fleet, days):
    features = FeatureRegistry()
    make_residual(days, fleet, "bearing", ["load"], where=RUNNING, memory=(), registry=features)
    event = pl.concat(
        [lf.with_columns(features.get("bearing__residual").expr()) for lf in days.values()]
    ).collect()
    assert event.filter(pl.col("load") == 0)["bearing__residual"].null_count() == (
        event.filter(pl.col("load") == 0).height
    )
    assert event.filter(pl.col("load") > 0)["bearing__residual"].null_count() == 0


def test_an_asset_that_was_not_fitted_gets_the_common_fit(fleet, days):
    features = FeatureRegistry()
    known = days.subset(k for k in days if days.windows[k][0] != "P_4")
    fit = make_residual(
        known, fleet, "bearing", ["load", "ambient"], where=RUNNING, memory=(), registry=features
    )
    assert set(fit.coefficients) == {"P_1", "P_2", "P_3", None}
    table = to_period(days, fleet, aggregators=["mean"], feature_registry=features)
    unseen = table.filter(pl.col("asset_id") == "P_4")
    assert unseen["bearing__residual__mean"].std() < 0.3 * unseen["bearing__mean"].std()


def test_residuals_refuse_what_they_cannot_fit(fleet, days):
    with pytest.raises(ValueError, match="other than the channel"):
        make_residual(days, fleet, "bearing", ["bearing"], registry=FeatureRegistry())
    with pytest.raises(ValueError, match="too few to fit"):
        make_residual(
            days, fleet, "bearing", ["load"], where=pl.col("load") > 1e6, registry=FeatureRegistry()
        )


# ── deviations ───────────────────────────────────────────────────────────────


def test_the_hidden_fault_is_found_only_once_the_conditions_are_out(fleet, days, tmp_path):
    features = FeatureRegistry()
    make_residual(
        days, fleet, "bearing", ["load", "ambient"], where=RUNNING, memory=(6,), registry=features
    )
    table = to_period(days, fleet, aggregators=["mean"], feature_registry=features)
    raw = Run(table, cfg=fleet).deviations(features=["bearing__mean"]).frames["findings"]
    assert raw.empty or raw["shift"].max() < 0 or raw["asset_id"].iloc[0] != HOT[0]

    run = Run(table, cfg=fleet)
    result = run.deviations(features=["bearing__residual__mean"])
    top = result.frames["findings"].iloc[0]
    assert top["asset_id"] == HOT[0] and top["shift"] == pytest.approx(HOT[3], abs=0.4)
    assert abs(top["start"] - (START + timedelta(days=HOT[1]))) <= timedelta(days=1)
    assert abs(top["end"] - (START + timedelta(days=HOT[2]))) <= timedelta(days=1)
    assert top["peak_event"].startswith(HOT[0])

    run.save(tmp_path, name="r")
    for results in (run.ctx.results, ResultStore(tmp_path).load_run("r")):
        assert "When each asset changed" in figures_for_run(results)["deviations"][0][0]
    plt.close("all")


def _fleet_table(
    seed: int, assets: int = 5, windows: int = 60, features: int = 8, memory: float = 0.5
) -> pl.DataFrame:
    """Windows in which nothing happened: own levels, a common season, smooth noise."""
    rng = np.random.default_rng(seed)
    season = np.stack([4 * _smooth(rng, windows, 0.95) for _ in range(features)], axis=1)
    parts = []
    for a in range(assets):
        own = np.stack([_smooth(rng, windows, memory) for _ in range(features)], axis=1)
        values = own + season + rng.normal(0, 5, features)
        parts.append(
            pl.DataFrame(
                {
                    "asset_id": [f"A{a}"] * windows,
                    "event_start": [START + timedelta(weeks=w) for w in range(windows)],
                    **{f"f{i}": values[:, i] for i in range(features)},
                }
            )
        )
    return (
        pl.concat(parts).with_row_index("i").with_columns(event_id=pl.format("e{}", "i")).drop("i")
    )


@pytest.mark.parametrize("memory", [0.0, 0.5, 0.9])
def test_nothing_is_found_where_nothing_happened(memory):
    """The median of all assets as a reference gave false findings nearly every time."""
    n = [
        len(Run(_fleet_table(seed, memory=memory)).deviations().frames["findings"])
        for seed in range(20)
    ]
    assert np.mean(np.array(n) > 0) <= 0.2


@pytest.mark.parametrize("first, last", [(20, 23), (35, 60)])
def test_short_and_lasting_changes_are_found(first, last):
    """Judged by its own scatter, an asset with a lasting change passes as merely noisy."""
    table = _fleet_table(1)
    changed = (pl.col("asset_id") == "A2") & pl.col("event_start").is_between(
        START + timedelta(weeks=first), START + timedelta(weeks=last - 1)
    )
    table = table.with_columns(f3=pl.col("f3") - pl.when(changed).then(9.0).otherwise(0.0))
    top = Run(table).deviations().frames["findings"].iloc[0]
    assert (top["asset_id"], top["feature"]) == ("A2", "f3") and top["shift"] < -6
    assert top["lasts_to_the_end"] == (last == 60)


def test_one_asset_astray_does_not_make_the_others_look_unusual():
    table = _fleet_table(2, assets=3, memory=0.0)
    changed = (pl.col("asset_id") == "A0") & (pl.col("event_start") > START + timedelta(weeks=40))
    table = table.with_columns(f1=pl.col("f1") + pl.when(changed).then(30.0).otherwise(0.0))
    found = Run(table).deviations().frames["findings"]
    assert set(found["asset_id"]) == {"A0"}


def test_a_change_in_several_features_is_one_finding():
    table = _fleet_table(3)
    changed = (pl.col("asset_id") == "A1") & pl.col("event_start").is_between(
        START + timedelta(weeks=10), START + timedelta(weeks=14)
    )
    for name in ("f0", "f5"):
        table = table.with_columns(pl.col(name) + pl.when(changed).then(12.0).otherwise(0.0))
    found = Run(table).deviations().frames["findings"]
    assert len(found) == 1 and found["n_features"].iloc[0] == 2


def test_few_assets_are_compared_with_themselves_only():
    result = Run(_fleet_table(0, assets=2)).deviations()
    assert "itself only" in result.scalars["compared_with"]
    with pytest.raises(ValueError, match="No asset has"):
        Run(_fleet_table(0, windows=5)).deviations()


def test_gaps_and_constant_features_do_no_harm():
    table = _fleet_table(4).with_columns(
        flat=pl.lit(1.0), f2=pl.when(pl.col("asset_id") == "A3").then(None).otherwise("f2")
    )
    table = table.filter(pl.int_range(pl.len()) % 7 != 0)
    result = Run(table).deviations()
    assert result.scalars["n_features_constant"] == 1 and len(result.frames["findings"]) <= 1


def test_the_reference_leaves_the_asset_itself_out():
    table = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert unusual(table)[1].tolist() == [6.0, -3.0, -3.0]
    astray = np.abs(table) > 5
    assert unusual(table, leave_out=astray)[1].tolist() == [6.0, 0.0, 0.0]


def test_a_stretch_bridges_one_quiet_window_but_not_two():
    z = np.array([0, 6, 1, 6, 0, 0, 3, 0, -7, np.nan, 0])
    assert _stretches(z, 5.0) == [(1, 3), (8, 8)]
