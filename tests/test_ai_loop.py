"""The agent loop, driven by a stub backend. No network, no credentials."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from tessa.ai import tools
from tessa.ai.loop import BackendTurn, ToolCall, parse_arguments, run_loop
from tessa.ai.session import drop_session


@dataclass
class StubBackend:
    """Replays a scripted list of turns and records what the loop sent back."""

    script: list[BackendTurn]
    name: str = "stub"
    model: str = "stub-1"
    calls: int = 0
    seen_messages: list[list[dict]] = field(default_factory=list)
    tools_last_call: list = field(default_factory=list)

    def tool_schemas(self):
        return [{"name": "stub"}]

    def complete(self, system, messages, tools):
        self.seen_messages.append([dict(m) for m in messages])
        self.tools_last_call = tools
        turn = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return turn

    def append_turn(self, messages, turn):
        messages.append({"role": "assistant", "content": turn.text, "_calls": turn.tool_calls})

    def append_results(self, messages, results):
        messages.append(
            {"role": "tool_batch", "content": [{"id": c.id, "payload": p} for c, p in results]}
        )


def _call(name="list_capabilities", args=None, cid="c1", raw=None, err=None):
    return ToolCall(
        id=cid, name=name, arguments=args or {}, raw_arguments=raw or "{}", parse_error=err
    )


# ── argument parsing ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        ({"a": 1}, {"a": 1}),
        ('{"a": 1}', {"a": 1}),
        ("", {}),
        (None, {}),
    ],
)
def test_parse_arguments_accepts_the_usual_shapes(raw, expected):
    parsed, error = parse_arguments(raw)
    assert parsed == expected and error is None


@pytest.mark.parametrize("raw", ["{not json", "[1,2]", '"a string"', "42"])
def test_parse_arguments_reports_bad_shapes(raw):
    parsed, error = parse_arguments(raw)
    assert parsed == {} and error


# ── loop mechanics ───────────────────────────────────────────────────────────


def test_loop_stops_when_the_model_stops_calling_tools():
    backend = StubBackend([BackendTurn(text="done", stop_reason="end_turn")])
    result = run_loop(backend, "sys", "go")
    assert result.turns == 1 and result.tool_calls == 0
    assert result.final_text == "done" and result.stopped_because == "end_turn"


def test_loop_executes_tools_then_continues():
    backend = StubBackend(
        [
            BackendTurn(tool_calls=[_call()], stop_reason="tool_use"),
            BackendTurn(text="finished", stop_reason="end_turn"),
        ]
    )
    result = run_loop(backend, "sys", "go")
    assert result.tool_calls == 1
    assert result.final_text == "finished"


def test_all_results_from_one_turn_go_back_together():
    """Splitting them teaches the model to stop making parallel calls."""
    backend = StubBackend(
        [
            BackendTurn(
                tool_calls=[_call(cid="a"), _call(cid="b"), _call(cid="c")],
                stop_reason="tool_use",
            ),
            BackendTurn(text="done", stop_reason="end_turn"),
        ]
    )
    run_loop(backend, "sys", "go")
    batches = [m for m in backend.seen_messages[-1] if m.get("role") == "tool_batch"]
    assert len(batches) == 1
    assert [r["id"] for r in batches[0]["content"]] == ["a", "b", "c"]


def test_calls_in_one_turn_run_in_order(synthetic_root, synthetic_labels):
    """The prompt promises this, so that a model can send a chain in one turn."""
    sid = tools.create_session(data_root=str(synthetic_root), labels_path=str(synthetic_labels))[
        "session_id"
    ]
    chain = [
        _call("build_events", {"session_id": sid}, "c1"),
        _call("seed_builtin_features", {"session_id": sid, "kinds": ["diff1"]}, "c2"),
        _call("materialize", {"session_id": sid, "feature_names": ["vibration__diff1"]}, "c3"),
    ]
    failed = []
    run_loop(
        StubBackend([BackendTurn(tool_calls=chain), BackendTurn(text="done")]),
        "sys",
        "go",
        on_event=lambda kind, p: failed.append(p["failed"]) if kind == "result" else None,
    )
    drop_session(sid)
    assert failed == [False, False, False]  # each needs the one before it


def test_unknown_tool_comes_back_as_a_recoverable_error():
    backend = StubBackend(
        [
            BackendTurn(tool_calls=[_call(name="no_such_tool")], stop_reason="tool_use"),
            BackendTurn(text="ok", stop_reason="end_turn"),
        ]
    )
    events = []
    run_loop(backend, "sys", "go", on_event=lambda k, p: events.append((k, p)))
    payload = next(p for k, p in events if k == "result")
    assert payload["failed"] is True
    assert json.loads(payload["payload"])["error"]["type"] == "UnknownTool"


def test_malformed_arguments_are_reported_not_executed():
    backend = StubBackend(
        [
            BackendTurn(
                tool_calls=[_call(err="arguments were not valid JSON: boom")],
                stop_reason="tool_use",
            ),
            BackendTurn(text="ok", stop_reason="end_turn"),
        ]
    )
    events = []
    run_loop(backend, "sys", "go", on_event=lambda k, p: events.append((k, p)))
    payload = json.loads(next(p for k, p in events if k == "result")["payload"])
    assert payload["error"]["type"] == "MalformedArguments"


# ── the caps ─────────────────────────────────────────────────────────────────


def test_turn_cap_still_produces_a_written_deliverable():
    """A capped run must not just stop mid-thought."""
    backend = StubBackend([BackendTurn(tool_calls=[_call()], stop_reason="tool_use")])
    result = run_loop(backend, "sys", "go", max_turns=3)
    assert result.stopped_because == "max_turns"
    assert result.turns == 3
    # The wrap-up turn is tool-free.
    assert backend.tools_last_call == []


def test_the_last_turns_are_announced():
    """Without it, agents went on previewing features until there was no turn to test one."""
    backend = StubBackend([BackendTurn(tool_calls=[_call(cid="a"), _call(cid="b")])])
    run_loop(backend, "sys", "go", max_turns=6, max_consecutive_failures=99)
    batches = [m["content"] for m in backend.seen_messages[-1] if m.get("role") == "tool_batch"]
    said = ["Turns left" in batch[-1]["payload"] for batch in batches]
    assert said == [False, True, True, True, True, False]  # none are left after the sixth
    assert "Turns left: 4." in batches[1][-1]["payload"]
    assert not any("Turns left" in batch[0]["payload"] for batch in batches)  # once per turn


def test_consecutive_failures_stop_a_stuck_model():
    backend = StubBackend([BackendTurn(tool_calls=[_call(name="bogus")], stop_reason="tool_use")])
    result = run_loop(backend, "sys", "go", max_turns=50, max_consecutive_failures=3)
    assert result.stopped_because == "too_many_failures"
    assert result.turns == 3


def test_a_successful_call_resets_the_failure_counter():
    good = BackendTurn(
        tool_calls=[_call(name="describe_analysis", args={"name": "separability"})],
        stop_reason="tool_use",
    )
    bad = BackendTurn(tool_calls=[_call(name="bogus")], stop_reason="tool_use")
    backend = StubBackend([bad, bad, good, bad, bad, BackendTurn(text="ok")])
    result = run_loop(backend, "sys", "go", max_turns=20, max_consecutive_failures=3)
    assert result.stopped_because != "too_many_failures"


def test_a_failing_wrap_up_does_not_mask_the_result():
    class Exploding(StubBackend):
        def complete(self, system, messages, tools):
            if not tools:
                raise RuntimeError("wrap-up exploded")
            return super().complete(system, messages, tools)

    backend = Exploding([BackendTurn(text="partial", tool_calls=[_call()], stop_reason="tool_use")])
    result = run_loop(backend, "sys", "go", max_turns=2)
    assert result.stopped_because == "max_turns"
    assert result.final_text == "partial"


def test_usage_is_accumulated_across_turns():
    backend = StubBackend(
        [
            BackendTurn(tool_calls=[_call()], usage={"prompt_tokens": 10}, stop_reason="tool_use"),
            BackendTurn(text="done", usage={"prompt_tokens": 5}),
        ]
    )
    assert run_loop(backend, "sys", "go").usage["prompt_tokens"] == 15


def test_large_payloads_are_truncated_before_reaching_the_model():
    backend = StubBackend(
        [
            BackendTurn(
                tool_calls=[_call(name="describe_analysis", args={"name": "separability"})],
                stop_reason="tool_use",
            ),
            BackendTurn(text="done"),
        ]
    )
    events = []
    run_loop(backend, "sys", "go", on_event=lambda k, p: events.append((k, p)))
    payload = next(p for k, p in events if k == "result")["payload"]
    assert len(payload) <= 20_000 + 200


# -- failures and warnings from the backend -----------------------------------


def test_a_failing_model_call_ends_the_run_without_losing_it():
    """A local server that dies mid-run (OOM, restart) must not discard the work."""

    class Dying(StubBackend):
        def complete(self, system, messages, tools):
            if self.calls == 1:
                raise ConnectionError("model runner has unexpectedly stopped")
            return super().complete(system, messages, tools)

    backend = Dying([BackendTurn(text="working", tool_calls=[_call()], stop_reason="tool_use")])
    events = []
    result = run_loop(backend, "sys", "go", on_event=lambda k, p: events.append((k, p)))

    assert result.stopped_because == "backend_error"
    assert "unexpectedly stopped" in result.error
    assert (result.turns, result.tool_calls, result.final_text) == (1, 1, "working")
    assert any(k == "error" for k, _ in events)


def test_backend_warnings_are_passed_on():
    backend = StubBackend([BackendTurn(text="done", warnings=["recovered 1 tool call"])])
    events = []
    run_loop(backend, "sys", "go", on_event=lambda k, p: events.append((k, p)))
    assert ("warning", {"message": "recovered 1 tool call"}) in events


def test_reasoning_is_passed_on_for_display():
    backend = StubBackend([BackendTurn(text="done", reasoning="weigh the pairs")])
    events = []
    run_loop(backend, "sys", "go", on_event=lambda k, p: events.append((k, p)))
    assert ("reasoning", {"text": "weigh the pairs"}) in events


# -- a bounded context window -------------------------------------------------


@dataclass
class SlottedStub(StubBackend):
    """A stub whose tool results can be compacted, like the real backends'."""

    max_tokens: int = 0

    def result_slots(self, messages):
        return [
            (entry, "payload")
            for m in messages
            if m.get("role") == "tool_batch"
            for entry in m["content"]
        ]


@pytest.fixture
def big_results(monkeypatch):
    """Every tool returns a 3 000-character payload."""
    from tessa.ai import loop

    monkeypatch.setattr(loop.tool_module, "call_tool", lambda name, args: {"blob": "x" * 3_000})


def _payloads(messages):
    return [e["payload"] for m in messages if m.get("role") == "tool_batch" for e in m["content"]]


def test_old_results_are_elided_to_stay_inside_the_window(big_results):
    from tessa.ai.loop import CHARS_PER_TOKEN, ELIDED, prompt_tokens

    turns = [BackendTurn(tool_calls=[_call(cid=f"c{i}")], stop_reason="tool_use") for i in range(8)]
    backend = SlottedStub([*turns, BackendTurn(text="done")])
    system = "sys"
    # Room for about four results.
    room = 4 * 3_100
    fixed = prompt_tokens(system + json.dumps(backend.tool_schemas()))
    context = fixed + int(room / CHARS_PER_TOKEN)

    events = []
    result = run_loop(
        backend, system, "go", context_tokens=context, on_event=lambda k, p: events.append((k, p))
    )

    assert result.final_text == "done"
    assert any(k == "compact" for k, _ in events)
    last_request = backend.seen_messages[-1]
    payloads = _payloads(last_request)
    assert len(payloads) == 8
    assert payloads[0] == ELIDED, "the oldest result goes first"
    assert payloads[-1] != ELIDED, "the result the model has not read yet stays"
    assert len(json.dumps(last_request, default=str)) <= room


def test_nothing_is_elided_without_a_context_window(big_results):
    from tessa.ai.loop import ELIDED

    turns = [BackendTurn(tool_calls=[_call(cid=f"c{i}")], stop_reason="tool_use") for i in range(6)]
    backend = SlottedStub([*turns, BackendTurn(text="done")])
    run_loop(backend, "sys", "go")
    assert ELIDED not in _payloads(backend.seen_messages[-1])


def test_a_small_window_caps_each_result(monkeypatch):
    from tessa.ai import loop

    monkeypatch.setattr(loop.tool_module, "call_tool", lambda name, args: {"blob": "x" * 50_000})
    backend = SlottedStub(
        [BackendTurn(tool_calls=[_call()], stop_reason="tool_use"), BackendTurn(text="done")]
    )
    events = []
    run_loop(
        backend, "sys", "go", context_tokens=5_000, on_event=lambda k, p: events.append((k, p))
    )
    payload = next(p for k, p in events if k == "result")["payload"]
    # Half the room, which is well under the default 20 000-character cap.
    assert len(payload) < 5_000 * loop.CHARS_PER_TOKEN / 2 + 100


def test_the_reply_reserve_comes_out_of_the_window(big_results):
    """Room for the reply is not room for the conversation (vLLM rejects the overlap)."""
    turns = [BackendTurn(tool_calls=[_call(cid=f"c{i}")], stop_reason="tool_use") for i in range(4)]
    roomy = SlottedStub([*turns, BackendTurn(text="done")])
    tight = SlottedStub([*turns, BackendTurn(text="done")], max_tokens=4_000)

    def compactions(backend):
        events = []
        run_loop(backend, "sys", "go", context_tokens=8_000, on_event=lambda k, p: events.append(k))
        return events.count("compact")

    assert compactions(roomy) == 0
    assert compactions(tight) > 0


def test_a_window_too_small_for_the_prompt_warns_instead_of_crashing():
    backend = SlottedStub([BackendTurn(text="done")])
    events = []
    result = run_loop(
        backend, "x" * 10_000, "go", context_tokens=100, on_event=lambda k, p: events.append(k)
    )
    assert result.final_text == "done"
    assert "warning" in events


@dataclass
class ThinkingStub(SlottedStub):
    """A stub that keeps each turn's reasoning in its assistant message."""

    def append_turn(self, messages, turn):
        super().append_turn(messages, turn)
        if turn.reasoning:
            messages[-1]["reasoning"] = turn.reasoning

    def reasoning_slots(self, messages):
        return [(m, "reasoning") for m in messages if "reasoning" in m]


def test_old_reasoning_is_dropped_before_any_tool_result(monkeypatch):
    """Reasoning led to calls whose results are still there; it is the cheaper loss."""
    from tessa.ai import loop
    from tessa.ai.loop import CHARS_PER_TOKEN, ELIDED, prompt_tokens

    monkeypatch.setattr(loop.tool_module, "call_tool", lambda name, args: {"blob": "x" * 1_000})
    turns = [
        BackendTurn(reasoning="r" * 3_000, tool_calls=[_call(cid=f"c{i}")], stop_reason="tool_use")
        for i in range(4)
    ]
    backend = ThinkingStub([*turns, BackendTurn(text="done")])
    # Room for three turns with their reasoning, not four.
    fixed = prompt_tokens("sys" + json.dumps(backend.tool_schemas()))
    context = fixed + int(12_000 / CHARS_PER_TOKEN)

    events = []
    run_loop(
        backend, "sys", "go", context_tokens=context, on_event=lambda k, p: events.append((k, p))
    )

    compactions = [p for k, p in events if k == "compact"]
    assert compactions and all(p["reasoning_dropped"] > 0 for p in compactions)
    assert all(p["elided"] == 0 for p in compactions)
    last_request = backend.seen_messages[-1]
    assistant = [m for m in last_request if m.get("role") == "assistant"]
    assert "reasoning" not in assistant[0], "the oldest reasoning goes first"
    assert "reasoning" in assistant[-1], "the newest reasoning stays"
    assert ELIDED not in _payloads(last_request)
