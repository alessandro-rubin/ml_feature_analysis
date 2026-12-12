"""What the user says about the data: reading it, showing it, enforcing it."""

from __future__ import annotations

import pytest

from tessa.ai import cli, tools
from tessa.ai.background import BACKGROUND_ENV, load_background
from tessa.ai.prepare import prepare
from tessa.ai.session import drop_session, get_session, list_sessions

CONTEXT = """
about = "Pumps in a water plant."

[classes]
surge = "Pressure oscillates"
typo = "Not a class"

[channels.vibration]
unit = "mm/s"
description = "Drive end, vertical"

[channels.pressure]
description = "Derived from the fault log"
use = false

[channels.no_such_channel]
unit = "bar"
"""


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(BACKGROUND_ENV, raising=False)
    before = set(list_sessions())
    yield
    for session_id in set(list_sessions()) - before:
        drop_session(session_id)


@pytest.fixture
def context(tmp_path):
    path = tmp_path / "context.toml"
    path.write_text(CONTEXT, encoding="utf-8")
    return str(path)


@pytest.fixture
def session_id(synthetic_root, synthetic_labels, context):
    created = tools.create_session(str(synthetic_root), str(synthetic_labels), context_path=context)
    return created["session_id"]


def test_the_model_is_told_what_the_user_wrote(synthetic_root, synthetic_labels, context):
    created = tools.create_session(str(synthetic_root), str(synthetic_labels), context_path=context)
    told = created["background"]
    assert told["about"] == "Pumps in a water plant."
    assert told["excluded_channels"] == {"pressure": "Derived from the fault log"}
    assert "typo" in told["classes_not_in_the_labels"]

    described = tools.describe_data(created["session_id"])
    vibration = next(c for c in described["channels"] if c["name"] == "vibration")
    assert vibration["unit"] == "mm/s" and vibration["description"] == "Drive end, vertical"
    assert described["described_but_not_in_this_asset"] == ["no_such_channel"]


def test_without_a_context_file_nothing_is_added(synthetic_root, synthetic_labels):
    created = tools.create_session(str(synthetic_root), str(synthetic_labels))
    assert "background" not in created
    described = tools.describe_data(created["session_id"])
    assert "excluded_channels" not in described
    assert "pressure" in described["numeric_channels"]


def test_a_channel_the_user_ruled_out_cannot_be_reached(session_id):
    assert "pressure" not in tools.describe_data(session_id)["numeric_channels"]
    refused = tools.build_events(session_id, columns=["vibration", "pressure"])
    assert "Derived from the fault log" in refused["error"]["message"]

    tools.build_events(session_id)
    assert "pressure" not in get_session(session_id).channels()
    assert "error" in tools.preview_feature(session_id, 'pl.col("pressure")')
    assert "error" in tools.view_series(session_id, ["pressure"])
    table = tools.materialize(session_id)
    assert not [c for c in table["columns_sample"] if c.startswith("pressure")]


def test_it_applies_without_the_model_asking_for_it(
    synthetic_root, synthetic_labels, context, monkeypatch, quick_separability
):
    monkeypatch.setenv(BACKGROUND_ENV, context)
    text = prepare(str(synthetic_root), str(synthetic_labels))
    assert "Pumps in a water plant." in text
    assert '"pressure__' not in text


def test_a_channel_list_is_read_and_can_be_overruled(tmp_path):
    (tmp_path / "signals.csv").write_text(
        "column,unit,description,original\nflow,m3/h,Discharge flow,s1\nspeed,,Shaft speed,s2\n",
        encoding="utf-8",
    )
    path = tmp_path / "context.toml"
    path.write_text('channel_list = "signals.csv"\n[channels.speed]\nuse = false\n')
    known = load_background(path)
    assert known.note("flow") == {"unit": "m3/h", "description": "Discharge flow"}
    assert known.note("speed") == {"description": "Shaft speed"}
    assert known.excluded() == {"speed": "Shaft speed"}


@pytest.mark.parametrize(
    "text, complaint",
    [
        ("about = ", "not valid TOML"),
        ("abuot = 'x'", "unknown entry 'abuot'"),
        ("[channels.a]\nused = false", "unknown entry 'used'"),
        ("[channels.a]\nuse = 'no'", "use must be bool"),
        ("[channels]\na = 'bar'", "must be a table"),
        ("[classes]\nfault = 3", "fault must be str"),
        ("channel_list = 'nope.csv'", "does not exist"),
    ],
)
def test_a_mistake_is_reported_not_ignored(tmp_path, text, complaint):
    """An ignored ``use = false`` would let a leak through."""
    path = tmp_path / "context.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=complaint):
        load_background(path)


def test_a_channel_list_without_the_needed_columns_is_refused(tmp_path):
    (tmp_path / "list.csv").write_text("tag,unit\na,bar\n")
    path = tmp_path / "context.toml"
    path.write_text('channel_list = "list.csv"')
    with pytest.raises(ValueError, match="needs a 'channel' column"):
        load_background(path)


def test_the_command_line_checks_the_file_before_any_model_call(
    synthetic_root, tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(cli, "_build_backend", lambda args: pytest.fail("a model was set up"))
    missing = ["--context", str(tmp_path / "nope.toml")]
    assert cli.main(["--data-root", str(synthetic_root), "--goal", "Why?", *missing]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_the_context_is_saved_with_the_run(session_id, quick_separability):
    import json
    from pathlib import Path

    tools.build_events(session_id)
    tools.materialize(session_id)
    tools.run_analysis(session_id, "pairwise")
    saved = tools.save_run(session_id, name="with_context")
    manifest = json.loads((Path(saved["path"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["background"]["about"] == "Pumps in a water plant."
    assert "pressure" in manifest["excluded_channels"]
