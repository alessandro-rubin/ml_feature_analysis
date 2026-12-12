"""``tessa-agent`` end to end, with a scripted model."""

from __future__ import annotations

import pytest

from tessa.ai import cli
from tessa.ai.loop import BackendTurn


class OneAnswer:
    name, model = "stub", "stub-1"

    def __init__(self):
        self.opening = None

    def tool_schemas(self):
        return []

    def complete(self, system, messages, tools):
        self.opening = messages[0]["content"]
        return BackendTurn(text="my report", stop_reason="stop")


@pytest.fixture
def backend(monkeypatch):
    stub = OneAnswer()
    monkeypatch.setattr(cli, "_build_backend", lambda args: (stub, None))
    return stub


@pytest.fixture
def arguments(synthetic_root, synthetic_labels):
    return ["--data-root", str(synthetic_root), "--labels", str(synthetic_labels), "--goal", "Why?"]


def test_a_run_prints_the_report(backend, arguments, capsys):
    assert cli.main(arguments) == 0
    assert "my report" in capsys.readouterr().out
    assert "Goal: Why?" in backend.opening
    assert "Start by creating a session" in backend.opening


def test_prepare_hands_the_first_analysis_to_the_model(backend, arguments, monkeypatch):
    monkeypatch.setattr(cli, "prepare", lambda root, labels: f"prepared from {labels}")
    assert cli.main([*arguments, "--prepare", "--max-turns", "7"]) == 0
    assert f"prepared from {arguments[3]}" in backend.opening
    assert "You have 7 turns" in backend.opening
    assert "Start by creating a session" not in backend.opening


def test_an_api_failure_ends_the_run_without_a_traceback(backend, arguments, capsys, monkeypatch):
    def fail(*_):
        raise ConnectionError("502")

    monkeypatch.setattr(backend, "complete", fail)
    assert cli.main(arguments) == 1
    assert "ConnectionError: 502" in capsys.readouterr().out


def test_trace_without_credentials_explains_itself(backend, arguments, monkeypatch, capsys):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert cli.main([*arguments, "--trace"]) == 2
    assert "LANGFUSE_PUBLIC_KEY" in capsys.readouterr().err


def test_a_missing_data_root_is_reported(capsys):
    assert cli.main(["--data-root", "does/not/exist", "--goal", "x"]) == 2
    assert "data-root not found" in capsys.readouterr().err
