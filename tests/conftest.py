"""Shared synthetic dataset for the AI-layer tests.

The generator lives in :mod:`tessa.ai.demo_data` so the tests, the ``--make-demo``
CLI flag and the documentation all describe the same data. It is not imported
from ``demo.py``, which calls ``matplotlib.use("Agg")`` and
``sys.stdout.reconfigure`` at import time.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tessa.ai.demo_data import generate


@pytest.fixture(autouse=True)
def _tests_may_write_to_tmp(monkeypatch, tmp_path_factory):
    """Agent tools only write below the working directory unless the user says otherwise."""
    monkeypatch.setenv("TESSA_OUTPUT_ROOT", str(tmp_path_factory.getbasetemp()))


@pytest.fixture(scope="session")
def _synthetic(tmp_path_factory) -> tuple[Path, Path]:
    return generate(tmp_path_factory.mktemp("synthetic_data"))


@pytest.fixture(scope="session")
def synthetic_root(_synthetic) -> Path:
    """Data root holding per-asset parquet files."""
    return _synthetic[0]


@pytest.fixture(scope="session")
def synthetic_labels(_synthetic) -> Path:
    """Label table for the synthetic data."""
    return _synthetic[1]


@pytest.fixture
def quick_separability(monkeypatch):
    """Few permutations, small forests and one process, for tests that are not about
    the statistics. Starting a worker per core alone costs 12 seconds on Windows.
    """
    from tessa.analysis import SeparabilityTest, importance, separability
    from tessa.analysis.base import seeded

    init = SeparabilityTest.__init__
    defaults = tuple(20 if d == 200 else d for d in init.__defaults__)
    assert defaults != init.__defaults__, "n_permutations no longer defaults to 200"
    monkeypatch.setattr(init, "__defaults__", defaults)
    for module in (importance, separability):
        monkeypatch.setattr(module, "seeded", lambda p, cfg: {**seeded(p, cfg), "n_estimators": 10})
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
