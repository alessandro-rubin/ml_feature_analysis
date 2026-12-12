"""Tools that look at the signals, on data whose structure is known."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tessa.ai import explore, tools
from tessa.ai.evals.tasks import TASKS, generate
from tessa.ai.session import drop_session, get_session, list_sessions


@pytest.fixture(autouse=True)
def _clean_sessions():
    before = set(list_sessions())
    yield
    for session_id in set(list_sessions()) - before:
        drop_session(session_id)


@pytest.fixture
def opened(tmp_path):
    """Open a session with built events on one of the eval tasks."""

    def open_task(name: str) -> str:
        data = generate(TASKS[name], 0, tmp_path / name)
        session_id = tools.create_session(str(data.visible_root), str(data.visible_labels))[
            "session_id"
        ]
        tools.build_events(session_id)
        return session_id

    return open_task


def _row(payload, channel):
    return next(r for r in payload["rows"] if r["channel"] == channel)


# ── profile_channels ─────────────────────────────────────────────────────────


def test_profile_shows_what_the_order_of_the_samples_hides(opened):
    """Shuffled samples have the same mean, spread, min and max."""
    found = tools.profile_channels(opened("ordering"))
    assert found["rows"][0]["channel"] == "vibration"
    assert found["rows"][0]["best_statistic"] == "smoothness"
    assert found["rows"][0]["best_auc"] == 1.0
    by_class = found["rows"][0]["by_class"]
    assert by_class["normal"]["smoothness"] > 0.9 and abs(by_class["fault"]["smoothness"]) < 0.2


def test_profile_tells_how_the_data_is_sampled(opened):
    sampling = tools.profile_channels(opened("ordering"))["sampling"]
    assert sampling["seconds_between_samples_median"] == 60
    assert sampling["rows_per_event_median"] == 240
    assert "warning" not in sampling


def test_a_label_in_disguise_is_pointed_out(opened):
    found = tools.profile_channels(opened("leak"))
    assert "exclude_channels" in _row(found, "operator_review_code")["warning"]
    assert not [r for r in found["rows"][1:] if "warning" in r]


def _write(root, events):
    """One asset per entry of ``events``: lists of (class, {channel: values})."""
    start, labels = datetime(2024, 1, 1), []
    for asset, recorded in events.items():
        (root / asset).mkdir(parents=True)
        frames, begin = [], start
        for name, channels in recorded:
            n = len(next(iter(channels.values())))
            stamps = [begin + timedelta(minutes=i) for i in range(n)]
            frames.append(pl.DataFrame({"timestamp": stamps, **channels}))
            labels.append({"asset_id": asset, "start": stamps[0], "end": stamps[-1], "class": name})
            begin = stamps[-1] + timedelta(minutes=1)
        pl.concat(frames).write_parquet(root / asset / "sensor_20240101_20240131.parquet")
    path = root.parent / "labels.parquet"
    pl.DataFrame(labels).write_parquet(path)
    session_id = tools.create_session(str(root), str(path))["session_id"]
    tools.build_events(session_id)
    return session_id


def test_a_state_that_changes_within_events_is_pointed_out_too(tmp_path):
    """As in the wind-farm data, where the leaking status is not constant."""
    rng = np.random.default_rng(0)

    def event(fault):
        status = np.where(np.arange(60) < 5, 0.0, 4.0) if fault else np.zeros(60)
        return ("fault" if fault else "ok", {"status": status, "x": rng.normal(size=60)})

    events = {a: [event(i % 2) for i in range(6)] for a in ("A1", "A2")}
    found = tools.profile_channels(_write(tmp_path / "data", events))
    assert "warning" in _row(found, "status")


def test_classes_that_differ_in_length_are_pointed_out(tmp_path):
    rng = np.random.default_rng(0)
    events = {
        a: [(name, {"x": rng.normal(size=n)}) for name, n in (("ok", 200), ("fault", 80)) * 3]
        for a in ("A1", "A2")
    }
    sampling = tools.profile_channels(_write(tmp_path / "data", events))["sampling"]
    assert sampling["rows_by_class_median"] == {"fault": 80, "ok": 200}
    assert "Minima, maxima" in sampling["warning"]


def test_gaps_and_dead_channels_do_not_break_the_tools(tmp_path):
    rng = np.random.default_rng(0)

    def event():
        slow = [float(i) if i % 10 == 0 else None for i in range(100)]
        dead = pl.Series([None] * 100, dtype=pl.Float64)
        return {"fast": rng.normal(size=100), "slow": slow, "dead": dead, "flat": [1.0] * 100}

    events = {a: [(c, event()) for c in ("ok", "fault") * 3] for a in ("A1", "A2")}
    session_id = _write(tmp_path / "data", events)
    profile = tools.profile_channels(session_id)
    assert _row(profile, "dead")["missing_fraction"] == 1.0
    assert _row(profile, "dead")["min"] is None
    assert _row(profile, "slow")["missing_fraction"] == pytest.approx(0.9)
    assert "error" not in tools.relate_channels(session_id)
    assert "error" not in tools.view_series(session_id, ["fast", "dead"], points=5, center=True)
    assert "error" not in tools.search_features(session_id)


# ── view_series ──────────────────────────────────────────────────────────────


@pytest.fixture
def drifting(tmp_path):
    """Faults rise in the second half; every event has its own level."""
    rng = np.random.default_rng(0)

    def event(fault):
        rise = np.clip(np.arange(120) - 60, 0, None) / 10 if fault else np.zeros(120)
        return ("fault" if fault else "ok", {"x": rng.uniform(-50, 50) + rise})

    return _write(
        tmp_path / "data", {a: [event(i % 2) for i in range(8)] for a in ("A1", "A2", "A3")}
    )


def test_view_shows_when_the_classes_part(drifting):
    found = tools.view_series(drifting, ["x"], points=6, center=True)
    course = found["channels"]["x"]
    assert course["ok"]["median"] == pytest.approx([0] * 6, abs=1e-6)
    fault = course["fault"]["median"]
    assert fault[0] == pytest.approx(fault[2]) and fault[5] - fault[2] > 4
    assert found["events_per_class"] == {"fault": 12, "ok": 12}


def test_view_enlarges_a_part_of_one_event(drifting):
    event = tools.view_series(drifting, ["x"])["example_event_ids"]["fault"][0]
    found = tools.view_series(drifting, ["x"], event_ids=[event], points=3, start=0.0, end=0.5)
    shown = found["events"][event]
    assert shown["class"] == "fault"
    assert shown["channels"]["x"]["min"] == pytest.approx(shown["channels"]["x"]["max"])


def test_view_takes_features_too(drifting):
    tools.create_feature(drifting, "step", 'pl.col("x").diff()', rationale="rate of change")
    course = tools.view_series(drifting, ["step"], points=4)["channels"]["step"]
    assert course["fault"]["median"][3] == pytest.approx(0.1, abs=1e-3)


@pytest.mark.parametrize(
    "arguments, hint",
    [
        ({"channels": ["nope"]}, "Numeric channels"),
        ({"channels": ["x"], "event_ids": ["nope"]}, "without event_ids"),
        ({"channels": ["x"], "start": 0.8, "end": 0.2}, ""),
        ({"channels": ["x"], "points": 5000}, "points"),
    ],
)
def test_view_explains_what_it_cannot_show(drifting, arguments, hint):
    error = tools.view_series(drifting, **arguments)["error"]
    assert hint in error.get("hint", "")


# ── relate_channels ──────────────────────────────────────────────────────────


def test_relate_finds_which_channel_moves_first(opened):
    best = tools.relate_channels(opened("lead_lag"))["rows"][0]
    assert (best["channel_a"], best["channel_b"]) == ("valve_position", "flow_rate")
    assert best["best_measure"] == "peak_lag" and best["best_auc"] == 1.0
    # Normally the flow follows the valve by 7 samples.
    assert best["by_class"]["normal"]["peak_lag"] == 7
    assert best["by_class"]["fault"]["peak_lag"] == -7


# ── search_features ──────────────────────────────────────────────────────────


def test_search_finds_a_ratio_and_exposes_luck(opened):
    session_id = opened("ratio")
    found = tools.search_features(session_id)
    best, others = found["rows"][0], found["rows"][1:]
    assert best["expression"] == 'pl.col("load") / pl.col("motor_current")'
    assert best["check_auc"] == 1.0
    assert all(r["check_auc"] < 0.8 for r in others)
    # What it returns can be used as it is, and it counts towards the caution.
    assert "error" not in tools.create_feature(session_id, "r", best["expression"], "physics")
    assert get_session(session_id).n_searched == found["n_tried"]


def test_search_builds_on_a_feature_of_the_model(opened):
    """Three channels: the physics comes from the model, the rest is brute force."""
    session_id = opened("efficiency")
    assert tools.search_features(session_id)["rows"][0]["check_auc"] < 0.8
    product = 'pl.col("flow_rate") * pl.col("discharge_pressure")'
    tools.create_feature(session_id, "hydraulic_power", product, rationale="power delivered")
    best = tools.search_features(session_id, ["hydraulic_power", "motor_power"])["rows"][0]
    assert best["check_auc"] == 1.0
    assert best["expression"] == f'({product}) / pl.col("motor_power")'


def test_search_refuses_what_it_cannot_write_down(opened):
    session_id = opened("ratio")
    tools.seed_builtin_features(session_id)
    refused = tools.search_features(session_id, ["load__roll_mean_10", "temperature"])
    assert "stock feature" in refused["error"]["message"]


def test_a_difference_that_turns_around_on_other_assets_is_exposed():
    """Perfect on each half by itself, but in opposite directions: worthless."""
    table = pl.DataFrame(
        {
            "asset_id": ["A"] * 6 + ["B"] * 6,
            "class": ["a", "b"] * 6,
            "f": [1.0, 2.0, 1.1, 2.1, 1.2, 2.2, 2.0, 1.0, 2.1, 1.1, 2.2, 1.2],
        }
    )
    (row,) = explore.rank_candidates(table, ["f"], "class", [("a", "b")])
    assert row["auc"] == 1.0 and row["check_auc"] == 0.0


def test_too_few_assets_means_no_check():
    """With one asset there is no other half to check on."""
    table = pl.DataFrame(
        {"asset_id": ["A"] * 6, "class": ["a", "b"] * 3, "f": [1.0, 2.0, 1.1, 2.1, 1.2, 2.2]}
    )
    assert explore.rank_candidates(table, ["f"], "class", [("a", "b")]) == [
        {"column": "f", "auc": 1.0, "check_auc": None}
    ]


# ── exclude_channels ─────────────────────────────────────────────────────────


def test_excluding_a_channel_removes_everything_built_on_it(opened):
    session_id = opened("leak")
    tools.seed_builtin_features(session_id)
    tools.materialize(session_id, feature_names="__all__")
    tools.materialize(session_id, sources=["load"], table_name="clean")

    out = tools.exclude_channels(session_id, ["operator_review_code"], "filled in afterwards")
    assert out["tables_removed"] == ["baseline"]
    assert all(n.startswith("operator_review_code") for n in out["features_removed"])
    session = get_session(session_id)
    assert session.active_table == "clean"
    assert "load__diff1" in session.features.names()

    table = tools.materialize(session_id, feature_names="__all__")
    assert "error" not in table
    assert not [c for c in session.tables["baseline"].columns if "operator" in c]
    assert tools.feature_ledger(session_id)["excluded_channels"] == {
        "operator_review_code": "filled in afterwards"
    }


def test_an_excluded_channel_has_no_say_in_the_holdout(tmp_path, quick_separability):
    data = generate(TASKS["leak"], 0, tmp_path)
    session_id = tools.create_session(
        str(data.visible_root), str(data.visible_labels), holdout_assets=["P05", "P06"]
    )["session_id"]
    tools.build_events(session_id)
    tools.exclude_channels(session_id, ["operator_review_code"], "filled in afterwards")
    tools.materialize(session_id)
    result = tools.confirm_on_holdout(session_id)
    assert "error" not in result
    assert result["holdout"]["verdict"] == "not confirmed"  # with the leak: confirmed


@pytest.mark.parametrize(
    "channels, reason, complaint",
    [
        (["nope"], "x", "Unknown channel"),
        (["load"], " ", "reason is required"),
        (["load", "motor_current", "temperature", "operator_review_code"], "x", "no channel"),
    ],
)
def test_exclude_refuses_mistakes(opened, channels, reason, complaint):
    error = tools.exclude_channels(opened("leak"), channels, reason)["error"]
    assert complaint in error["message"]
