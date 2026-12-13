"""The setup that runs before the model: same tools, no turns."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tessa.ai.prepare import prepare
from tessa.ai.prompts import system_prompt
from tessa.ai.session import drop_session, get_session, list_sessions
from tessa.ai.tools import TOOLS_BY_NAME


pytestmark = pytest.mark.usefixtures("quick_separability")


@pytest.fixture(autouse=True)
def _clean_sessions():
    before = set(list_sessions())
    yield
    for session_id in set(list_sessions()) - before:
        drop_session(session_id)


def _session(text: str):
    return get_session(re.search(r"session_id is (\w+)", text).group(1))


def test_it_leaves_a_session_with_a_characterized_baseline(synthetic_root, synthetic_labels):
    text = prepare(str(synthetic_root), str(synthetic_labels))
    session = _session(text)
    assert session.active_table == "baseline"
    assert "vibration__diff1" in session.features.names()
    assert "separability" in session.runs["baseline"].ctx.results
    assert "Continue with step 7" in text and '"verdict"' in text
    assert '"next"' not in text  # hints about steps that are already done


def test_a_failed_step_is_handed_to_the_model(synthetic_root, tmp_path):
    missing = prepare(str(synthetic_root), str(tmp_path / "nope.xlsx"))
    assert "did not finish" in missing and "does not exist" in missing
    assert "session_id is" not in missing


def test_without_labels_it_cuts_windows_and_looks_for_deviations(synthetic_root):
    text = prepare(str(synthetic_root), None)
    session = _session(text)
    assert session.windows == "1h" and session.active_table == "baseline"
    assert "deviations" in session.runs["baseline"].ctx.results
    assert "Continue with step 3" in text and "characterize_classes" not in text


def test_a_wide_store_falls_back_to_the_raw_channels(tmp_path):
    """40 channels with 5 stock features each are over the limit of 400 columns."""
    rng = np.random.default_rng(0)
    start, rows = datetime(2024, 1, 1), []
    for asset in ("A1", "A2"):
        (tmp_path / asset).mkdir()
        stamps = pl.datetime_range(start, start + timedelta(minutes=239), "1m", eager=True)
        channels = {f"s{i}": rng.normal(size=240) for i in range(40)}
        pl.DataFrame({"timestamp": stamps, **channels}).write_parquet(
            tmp_path / asset / "sensor_20240101_20240131.parquet"
        )
        for i in range(4):
            begin = start + timedelta(minutes=60 * i)
            end = begin + timedelta(minutes=59)
            rows.append({"asset_id": asset, "start": begin, "end": end, "class": "ab"[i % 2]})
    pl.DataFrame(rows).write_parquet(tmp_path / "labels.parquet")

    text = prepare(str(tmp_path), str(tmp_path / "labels.parquet"))
    assert "BudgetError" in text and "Continue with step 7" in text
    columns = _session(text).tables["baseline"].columns
    assert "s0__mean" in columns and not any("diff1" in c for c in columns)


def test_the_prompt_fits_the_question():
    labelled, unlabelled = system_prompt(), system_prompt(labelled=False)
    assert "WEAKEST CLASS PAIR" in labelled and "WEAKEST CLASS PAIR" not in unlabelled
    assert "not that it was faulty" in unlabelled and "create_residuals" in unlabelled
    assert "{chain}" not in labelled and '{"error": {...}}' in labelled
    for name in re.findall(r"^\d+\. (\w+)\(", unlabelled, flags=re.M):
        assert name in TOOLS_BY_NAME
