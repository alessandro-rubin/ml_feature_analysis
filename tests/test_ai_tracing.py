"""Langfuse tracing, driven by a fake client. No network, no credentials."""

from __future__ import annotations

import inspect
import types
from contextlib import contextmanager

import pytest

from tessa.ai import tools, tracing
from tessa.ai.loop import BackendTurn, ToolCall, run_loop


class FakeObservation:
    def __init__(self, parent, fields):
        self.parent = parent
        self.fields = fields

    def update(self, **fields):
        self.fields.update(fields)


class FakeClient:
    """Records observations and their nesting, like the Langfuse client does."""

    def __init__(self):
        self.seen: list[FakeObservation] = []
        self.active: FakeObservation | None = None
        self.flushed = 0

    @contextmanager
    def start_as_current_observation(self, **fields):
        obs = FakeObservation(self.active, fields)
        self.seen.append(obs)
        previous, self.active = self.active, obs
        try:
            yield obs
        finally:
            self.active = previous

    def flush(self):
        self.flushed += 1

    def named(self, name):
        return [o for o in self.seen if o.fields["name"] == name]


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    return fake


@pytest.fixture(autouse=True)
def _off_by_default(monkeypatch):
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_variable_read", False)
    monkeypatch.delenv("TESSA_TRACE", raising=False)


class StubBackend:
    name = "stub"
    model = "stub-1"

    def __init__(self, *script):
        self.script = list(script)

    def tool_schemas(self):
        return [{"name": "describe_analysis"}]

    def complete(self, system, messages, schemas):
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def append_turn(self, messages, turn):
        messages.append({"role": "assistant", "content": turn.text})

    def append_results(self, messages, results):
        messages.extend({"role": "tool", "content": p} for _, p in results)


def _calls(name, arguments=None, parse_error=None):
    return BackendTurn(
        tool_calls=[ToolCall("c1", name, arguments or {}, parse_error=parse_error)],
        usage={"prompt_tokens": 10, "completion_tokens": 2},
    )


# ── when it is on ────────────────────────────────────────────────────────────


def test_credentials_alone_do_not_enable_tracing(monkeypatch):
    """Editors load .env into test runs; that must not upload anything."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "p")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "s")
    assert not tracing.enabled()


def test_enable_names_the_missing_variables(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        tracing.enable()


def test_the_variable_without_credentials_warns_once_and_tools_still_work(monkeypatch, recwarn):
    monkeypatch.setenv("TESSA_TRACE", "1")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    for _ in range(2):
        assert "error" not in tools.describe_analysis("separability")
    assert [str(w.message)[:13] for w in recwarn] == ["TESSA_TRACE=1"]


def test_tools_behave_the_same_with_tracing_off():
    assert tools.describe_analysis("separability")["name"] == "separability"


# ── what it records ──────────────────────────────────────────────────────────


def test_a_run_nests_model_and_tool_calls_under_one_root(client):
    pytest.importorskip("langfuse")
    backend = StubBackend(
        _calls("describe_analysis", {"name": "separability"}), BackendTurn(text="done")
    )
    with tracing.run_trace("stub", "stub-1", "a goal") as root:
        run_loop(backend, "sys", "go")

    assert [o.fields["name"] for o in client.seen] == [
        "explore-classes",
        "decide-next-step",
        "describe_analysis",
        "decide-next-step",
    ]
    assert all(o.parent is root for o in client.seen[1:])
    generation = client.named("decide-next-step")[0].fields
    assert generation["model"] == "stub-1"
    assert generation["input"]["messages"][0] == {"role": "system", "content": "sys"}
    assert generation["input"]["tools"] == backend.tool_schemas()
    assert client.flushed == 1


def test_direct_tool_calls_are_recorded(client):
    """MCP clients and notebooks call the functions without the loop."""
    payload = tools.describe_analysis("separability")
    (obs,) = client.seen
    assert obs.fields["as_type"] == "tool" and obs.fields["output"] == payload


@pytest.mark.parametrize(
    "turn,kind",
    [
        (_calls("no_such_tool"), "UnknownTool"),
        (_calls("describe_analysis", {"bogus": 1}), "InvalidArgument"),
        (_calls("describe_analysis", parse_error="not JSON"), "MalformedArguments"),
        (_calls("describe_data", {"session_id": "nope"}), "NotFound"),
    ],
)
def test_every_kind_of_failed_call_is_recorded_once_as_an_error(client, turn, kind):
    run_loop(StubBackend(turn, BackendTurn(text="done")), "sys", "go")
    (obs,) = client.named(turn.tool_calls[0].name)
    assert obs.fields["level"] == "ERROR"
    assert obs.fields["status_message"].startswith(kind)


def test_a_crashed_run_is_still_flushed(client):
    pytest.importorskip("langfuse")
    with pytest.raises(ConnectionError):
        with tracing.run_trace("stub", "stub-1", "a goal"):
            run_loop(StubBackend(ConnectionError("502")), "sys", "go")
    assert client.flushed == 1


def test_wrapping_keeps_the_signatures_schemas_are_derived_from():
    assert "session_id" in inspect.signature(tools.describe_data).parameters


# ── provider differences ─────────────────────────────────────────────────────


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def test_openai_cached_tokens_are_not_counted_twice():
    raw = _ns(usage=_ns(prompt_tokens_details=_ns(cached_tokens=40), cost=0.002))
    turn = BackendTurn(usage={"prompt_tokens": 100, "completion_tokens": 5}, raw=raw)
    assert tracing.usage_fields(turn) == {
        "usage_details": {"input": 60, "input_cached_tokens": 40, "output": 5},
        "cost_details": {"total": 0.002},
    }


def test_anthropic_usage_is_already_exclusive():
    raw = _ns(usage=_ns(cache_creation_input_tokens=30))
    turn = BackendTurn(
        usage={"input_tokens": 7, "output_tokens": 2, "cache_read_input_tokens": 5}, raw=raw
    )
    assert tracing.usage_fields(turn)["usage_details"] == {
        "input": 7,
        "cache_read_input_tokens": 5,
        "cache_creation_input_tokens": 30,
        "output": 2,
    }


@pytest.mark.parametrize(
    "raw",
    [
        _ns(choices=[_ns(message=_ns(reasoning="because"))]),
        _ns(choices=[_ns(message=_ns(reasoning_content="because"))]),
        _ns(content=[_ns(type="thinking", thinking="because"), _ns(type="text", text="x")]),
    ],
)
def test_reasoning_is_captured_from_every_backend(raw):
    message = tracing.assistant_message(BackendTurn(text="x", raw=raw))
    assert message == {"role": "assistant", "content": "x", "reasoning": "because"}
