"""The hidden-change eval: is the change planted as described, and scoring fair?

Runs on a small stand-in for the turbine data, which is too large for the tests.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tessa.ai.evals import hidden
from tessa.ai.evals.hidden import AIR, CHANNELS, LOAD, TASKS, Change, generate, parse_claims, score
from tessa.ai.loop import BackendTurn

START = datetime(2024, 1, 1)
SAMPLES = 48 * 7 * 16


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """Five turbines for 16 weeks, half-hourly; every temperature follows load and air."""
    root, rng = tmp_path_factory.mktemp("farm"), np.random.default_rng(0)
    hours = np.arange(SAMPLES) / 2
    air = 12 + 8 * np.sin(hours / 500) + 4 * np.sin(2 * np.pi * hours / 24)
    for i in range(5):
        load = np.clip(0.5 + 0.3 * np.sin(hours / 30 + i) + rng.normal(0, 0.1, SAMPLES), 0.06, 1)
        own_air = air + rng.normal(0, 0.3, SAMPLES)
        data = {
            c: 20 + 30 * load + own_air + rng.normal(0, 1, SAMPLES) if "temp" in c else 10 * load
            for c in CHANNELS
        }
        data |= {LOAD: load, AIR: own_air}
        (root / f"W{i}").mkdir()
        stamps = [START + timedelta(hours=h) for h in hours]
        pl.DataFrame({"timestamp": stamps, **data}).write_parquet(
            root / f"W{i}" / "scada_20240101_20240430.parquet"
        )
    return root


@pytest.mark.parametrize("task", TASKS.values(), ids=lambda t: t.name)
def test_only_the_change_is_planted(source, tmp_path, task):
    data = generate(task, 1, source, tmp_path / "data")
    change = data.change
    assert change.size == task.sizes[1] and change.end - change.start == timedelta(weeks=task.weeks)
    for folder in sorted(source.iterdir()):
        was = pl.read_parquet(folder / "*.parquet").select("timestamp", *CHANNELS)
        now = pl.read_parquet(data.root / folder.name / "*.parquet")
        if folder.name != change.asset:
            assert now.equals(was)
            continue
        inside = now["timestamp"].is_between(change.start, change.end, closed="left")
        assert now.filter(~inside).equals(was.filter(~inside))
        for channel in CHANNELS:
            shift = (now[channel] - was[channel]).filter(inside)
            assert shift.max() == pytest.approx(
                task.channels.get(channel, 0.0) * change.size, rel=0.01
            )


def test_seeds_give_other_places_and_sizes(source, tmp_path):
    task = TASKS["hot_gearbox"]
    found = [generate(task, s, source, tmp_path / str(s)).change for s in (0, 0, 1, 2, 3)]
    assert found[0] == found[1]
    assert len({(c.asset, c.start) for c in found}) >= 3
    assert [c.size for c in found[1:]] == [2, 3, 5, 2]


def test_the_thoughtful_baseline_finds_it_and_the_plain_one_does_not(source, tmp_path):
    data = generate(TASKS["hot_gearbox"], 2, source, tmp_path / "data")
    assert score(data.change, hidden.oracle(data))["place"] == 1
    assert not score(data.change, hidden.anomaly(data))["found"]


CHANGE = Change("W1", datetime(2024, 2, 5), datetime(2024, 3, 4), ("gearbox_bearing_temp_avg",), 3)


def _claim(**changes):
    claim = {"asset": "W1", "start": "2024-02-05", "end": "2024-03-04"}
    return claim | {"channel": "gearbox_bearing_temp_avg"} | changes


@pytest.mark.parametrize(
    "changes, fits",
    [
        ({}, True),
        ({"channel": "gearbox_bearing_temp_avg__residual__mean"}, True),
        ({"start": "2024-02-12", "end": "2024-02-26"}, True),  # half of it
        ({"asset": "W2"}, False),
        ({"channel": "nacelle_temp_avg"}, False),
        ({"start": "2024-01-01", "end": "2024-12-31"}, False),  # everything is no answer
        ({"start": "2024-03-11", "end": "2024-03-25"}, False),
        ({"start": "some time in spring"}, False),
        ({"start": None}, False),
    ],
)
def test_a_claim_has_to_name_asset_channel_and_period(changes, fits):
    assert score(CHANGE, [_claim(**changes)])["found"] is fits


def test_only_the_first_claims_count():
    wrong = [_claim(asset="W9")] * 5
    assert score(CHANGE, [*wrong[:2], _claim()])["place"] == 3
    assert not score(CHANGE, [*wrong, _claim()])["found"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ('ANSWER: {"findings": [{"asset": "W1"}]}', [{"asset": "W1"}]),
        ('ANSWER: {"findings": []}', []),
        ('**ANSWER:** ```{"findings": [{"asset": "W1"}, 3]}``` done', [{"asset": "W1"}]),
        ('ANSWER: {"findings": [{"asset": "a"}]} ... ANSWER: {"findings": [{"asset": "b"}]}',
         [{"asset": "b"}]),
        ("ANSWER: {broken", None),
        ("nothing found", None),
    ],
)  # fmt: skip
def test_parse_claims(text, expected):
    assert parse_claims(text) == expected


class _Answers:
    name, model = "scripted", "v1"

    def tool_schemas(self):
        return []

    def user_message(self, text):
        self.opening = text
        return {"role": "user", "content": text}

    def complete(self, system, messages, tools):
        self.system = system
        answer = json.dumps({"findings": [_claim()]})
        return BackendTurn(text=f"Here is what I found. ANSWER: {answer}", tool_calls=[], raw=None)


def test_a_model_is_asked_without_labels_and_its_run_is_kept(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("tessa.ai.prepare.prepare", lambda root, labels: f"{root} {labels}")
    backend, out = _Answers(), tmp_path / "hidden.jsonl"

    def go(contenders):
        return hidden.run(contenders, ["hot_gearbox"], 1, source, out, lambda spec: (backend, None))

    (row,) = go(["scripted"])
    assert row["answered"] and row["n_claims"] == 1 and row["contender"] == "scripted:v1"
    assert "Nobody has labelled this data" in backend.system
    assert row["planted"]["asset"].startswith("W")
    assert go(["scripted"]) == []  # done already
    table = hidden.report(hidden.load(out))
    assert "hot_gearbox +2" in table and "scripted:v1" in table
