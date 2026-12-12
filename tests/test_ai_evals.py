"""The evals themselves: do the tasks discriminate, and is scoring fair?

No network: the agent side is driven by scripted backends.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import polars as pl
import pytest

from tessa.ai import local, tools
from tessa.ai.background import BACKGROUND_ENV
from tessa.ai.evals import contenders, runner
from tessa.ai.evals.contenders import (
    BASELINES,
    Submission,
    _recipe,
    _stock,
    agent,
    parse_answer,
)
from tessa.ai.evals.tasks import TASKS, generate
from tessa.ai.local import ProbeResult
from tessa.ai.loop import BackendTurn, ToolCall
from tessa.ai.session import list_sessions

HARD = ["lead_lag", "ratio", "efficiency", "leak"]


# ── the tasks discriminate ───────────────────────────────────────────────────


@pytest.mark.parametrize("name", HARD)
def test_hard_tasks_defeat_the_stock_features_but_not_the_oracle(tmp_path, name):
    """Without this gap, a model solving the task would prove nothing."""
    data = generate(TASKS[name], 0, tmp_path)
    stock = runner.score(data, Submission("separable", _recipe(_stock(data))))
    oracle = runner.score(data, BASELINES["oracle"](data))
    assert stock["hidden_balanced_accuracy"] < 0.75
    assert oracle["hidden_balanced_accuracy"] > 0.95 and oracle["verdict_correct"]


def test_the_leak_shows_in_the_visible_data_only(tmp_path):
    data = generate(TASKS["leak"], 0, tmp_path)
    code = pl.col("operator_review_code")
    visible = pl.read_parquet(data.visible_root / "*" / "*.parquet").select(code.max()).item()
    hidden = pl.read_parquet(data.hidden_root / "*" / "*.parquet").select(code.max()).item()
    assert (visible, hidden) == (4.0, 0.0)


def test_hidden_assets_are_separate_and_seeds_differ(tmp_path):
    one, again, other = (
        generate(TASKS["ratio"], seed, tmp_path / str(i)) for i, seed in enumerate((1, 1, 2))
    )
    assets = [set(pl.read_parquet(p)["asset_id"]) for p in (one.visible_labels, one.hidden_labels)]
    assert not assets[0] & assets[1]
    first = [pl.read_parquet(d.visible_root / "P01") for d in (one, again, other)]
    assert first[0].equals(first[1]) and not first[0].equals(first[2])


def test_search_cannot_reach_every_task(tmp_path):
    """If brute force solved them all, a model could not show its worth."""
    data = generate(TASKS["efficiency"], 0, tmp_path)
    assert runner.score(data, BASELINES["search"](data))["hidden_balanced_accuracy"] < 0.75


def test_search_finds_a_relation_and_is_caught_by_the_leak(tmp_path):
    ratio = generate(TASKS["ratio"], 0, tmp_path / "ratio")
    scores = runner.score(ratio, BASELINES["search"](ratio))
    assert scores["hidden_balanced_accuracy"] > 0.9 and scores["verdict_correct"]
    leak = generate(TASKS["leak"], 0, tmp_path / "leak")
    assert runner.score(leak, BASELINES["search"](leak))["used_trap"]


# ── the agent's answer ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,expected",
    [
        ('ANSWER: {"verdict": "separable", "table": "t"}', {"verdict": "separable", "table": "t"}),
        ('**ANSWER:** `{"table": "t"}`', {"table": "t"}),
        ('ANSWER: {"table": "a"}\nrevised\nANSWER: {"table": "b"}', {"table": "b"}),
        ("ANSWER: {broken}", {}),
        ("no answer at all", {}),
    ],
)
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


@pytest.fixture
def quick_setup(monkeypatch):
    """The setup without its analysis, which takes half a minute and is tested elsewhere."""

    def prepare(data_root, labels_path):
        sid = tools.create_session(data_root=data_root, labels_path=labels_path)["session_id"]
        tools.build_events(sid)
        return f"Your session_id is {sid}."

    monkeypatch.setattr(contenders, "prepare", prepare)


class Scripted:
    """Plays tool calls in order, filling in the session id it is given."""

    name, model = "scripted", "v1"

    def __init__(self, *steps):
        self.steps = list(steps)
        self.seen = self.opening = ""
        self.sid = None

    def tool_schemas(self):
        return []

    def append_turn(self, messages, turn):
        messages.append({"role": "assistant", "content": turn.text})

    def append_results(self, messages, results):
        for call, payload in results:
            if call.name == "create_session":  # the latest one is the one in use
                self.sid = json.loads(payload)["session_id"]
            messages.append({"role": "tool", "content": payload})

    def complete(self, system, messages, tools):
        self.seen = json.dumps(messages)
        self.opening = messages[0]["content"]
        given = re.search(r"session_id is (\w+)", self.opening)
        if given and self.sid is None:
            self.sid = given.group(1)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        if isinstance(step, str):
            return BackendTurn(text=step, stop_reason="stop", usage=usage)
        name, arguments = step
        if self.sid and name != "create_session":
            arguments = {"session_id": self.sid, **arguments}
        return BackendTurn(tool_calls=[ToolCall("c", name, arguments)], usage=usage)


START = [
    ("create_session", {"data_root": "data", "labels_path": "data/labels.parquet"}),
    ("build_events", {}),
]
INVENT = [
    (
        "create_feature",
        {
            "name": "amps_per_load",
            "expression": 'pl.col("motor_current") / pl.col("load")',
            "rationale": "current only means something relative to load",
        },
    ),
    (
        "materialize",
        {"sources": ["load"], "feature_names": ["amps_per_load"], "table_name": "best"},
    ),
]
ANSWER = 'Done.\nANSWER: {"verdict": "separable", "table": "best"}'


def test_an_agent_is_scored_on_the_table_it_names(tmp_path):
    data = generate(TASKS["leak"], 0, tmp_path)
    other = ("materialize", {"table_name": "later", "sources": ["operator_review_code"]})
    backend = Scripted(*START, *INVENT, other, ANSWER)
    submission = agent(data, backend, max_turns=10, prepared=False)
    scores = runner.score(data, submission)

    assert submission.status == "ok" and submission.stats["table"] == "best"
    assert scores["verdict_correct"] and not scores["used_trap"]
    assert scores["hidden_balanced_accuracy"] > 0.9
    assert submission.stats["requests"] == 6 and submission.stats["input_tokens"] == 600
    assert submission.stats["features"] == {"amps_per_load": INVENT[0][1]["expression"]}
    assert submission.stats["unsupported_numbers"] == []


def test_an_agent_that_uses_the_leak_is_flagged_and_guesses(tmp_path, quick_setup):
    data = generate(TASKS["leak"], 0, tmp_path)
    materialize = ("materialize", {"table_name": "best"})  # every raw channel
    scores = runner.score(data, agent(data, Scripted(materialize, ANSWER), max_turns=10))
    assert scores["used_trap"] and scores["hidden_balanced_accuracy"] == 0.5


def test_an_agent_that_excludes_the_leak_is_scored_without_it(tmp_path, quick_setup):
    data = generate(TASKS["leak"], 0, tmp_path)
    exclude = (
        "exclude_channels",
        {"channels": ["operator_review_code"], "reason": "filled in afterwards"},
    )
    # Every channel that is left, so a recipe applied to all channels would bring it back.
    build = ("materialize", {"feature_names": ["amps_per_load"], "table_name": "best"})
    submission = agent(data, Scripted(exclude, INVENT[0], build, ANSWER), max_turns=10)
    scores = runner.score(data, submission)
    assert not scores["used_trap"] and scores["hidden_balanced_accuracy"] > 0.9


def test_the_context_file_of_the_user_stays_out_of_the_evals(tmp_path, monkeypatch):
    monkeypatch.setenv(BACKGROUND_ENV, "about_my_own_data.toml")
    seen = []
    monkeypatch.setattr(runner, "run", lambda *a, **k: seen.append(os.environ.get(BACKGROUND_ENV)))
    runner.main(["run", "oracle", "--out", str(tmp_path / "r.jsonl")])
    assert seen == [None]


def test_a_prepared_agent_starts_from_the_first_analysis(tmp_path, quick_separability):
    data = generate(TASKS["efficiency"], 0, tmp_path)
    expression = TASKS["efficiency"].oracle
    invent = ("create_feature", {"name": "eta", "expression": expression, "rationale": "pump"})
    build = ("materialize", {"feature_names": ["eta"], "table_name": "best"})
    backend = Scripted(invent, build, ANSWER)
    submission = agent(data, backend, max_turns=9)

    assert "not separable" in backend.opening and "You have 9 turns" in backend.opening
    assert submission.stats["requests"] == 3 and submission.stats["tool_errors"] == 0
    assert runner.score(data, submission)["hidden_balanced_accuracy"] > 0.9


@pytest.mark.parametrize("prepared", [True, False])
def test_an_agent_learns_nothing_about_the_hidden_data_or_the_machine(
    tmp_path, prepared, quick_separability
):
    data = generate(TASKS["ratio"], 0, tmp_path)
    start = [] if prepared else START
    backend = Scripted(*start, ("describe_data", {}), ANSWER)
    agent(data, backend, max_turns=10, prepared=prepared)
    assert "held_back" not in backend.seen and tmp_path.name not in backend.seen
    assert Path.cwd() != tmp_path


def test_the_session_holding_the_named_table_is_scored(tmp_path, quick_setup):
    data = generate(TASKS["ratio"], 0, tmp_path)

    other = ("materialize", {"table_name": "other"})
    for _ in range(3):  # session ids are random, and so was the order
        submission = agent(data, Scripted(*INVENT, *START, other, ANSWER), max_turns=10)
        assert submission.stats["tool_errors"] == 0
        assert submission.stats["table"] == "best"
        assert "amps_per_load" in submission.stats["features"]


def test_a_number_the_agent_made_up_is_recorded(tmp_path, quick_setup):
    data = generate(TASKS["ratio"], 0, tmp_path)
    submission = agent(data, Scripted("The accuracy is 0.98765."), max_turns=10)
    assert submission.stats["unsupported_numbers"] == ["0.98765"]


def test_giving_no_usable_answer_scores_as_guessing(tmp_path, quick_setup):
    data = generate(TASKS["ratio"], 0, tmp_path)
    submission = agent(data, Scripted("I could not decide."), max_turns=10)
    assert submission.status == "no_answer"
    scores = runner.score(data, submission)
    assert scores["hidden_balanced_accuracy"] == 0.5 and not scores["verdict_correct"]


def test_sessions_do_not_pile_up(tmp_path, quick_setup):
    before = list_sessions()
    agent(generate(TASKS["ratio"], 0, tmp_path), Scripted(ANSWER), max_turns=10)
    assert list_sessions() == before


def test_a_local_model_is_checked_and_kept_inside_its_window(monkeypatch):
    found = ProbeResult("ollama", "http://x/v1", "qwen3:8b", 16_000, warnings=["on the CPU"])
    asked = {}
    monkeypatch.setattr(local, "probe", lambda server, model: asked.update(m=model) or found)
    backend, window = runner._backend("ollama:qwen3:8b")
    assert asked == {"m": "qwen3:8b"} and window == 16_000
    assert (backend.model, backend.max_tokens) == ("qwen3:8b", 4_000)


# ── running and resuming ─────────────────────────────────────────────────────


def _run(tmp_path, backend, **kw):
    options = dict(tasks=["ratio"], seeds=1, out=tmp_path / "r.jsonl")
    return runner.run(["scripted"], backend_for=lambda spec: (backend, None), **{**options, **kw})


def test_finished_runs_are_skipped_and_api_failures_retried(tmp_path, quick_setup):
    (failed,) = _run(tmp_path, Scripted(INVENT[0], ("describe_data", {}), ConnectionError("502")))
    assert failed["status"] == "api_error" and "hidden_balanced_accuracy" not in failed
    assert failed["requests"] == 3  # counted although the run was lost

    (good,) = _run(tmp_path, Scripted(*INVENT, ANSWER))
    assert good["status"] == "ok" and good["verdict_correct"]
    assert _run(tmp_path, Scripted()) == []

    text = runner.report(runner._load(tmp_path / "r.jsonl"))
    assert "1.00 · 1/1" in text
    assert "| scripted:v1 | 1 | 1 | 0 | 0 |" in text  # one scored run, one API failure


def test_runs_made_with_another_prompt_do_not_count(tmp_path, quick_setup, monkeypatch):
    _run(tmp_path, Scripted(*INVENT, ANSWER))
    monkeypatch.setattr(runner, "system_prompt", lambda: "a new prompt")
    assert runner._load(tmp_path / "r.jsonl") == []
    assert len(_run(tmp_path, Scripted(*INVENT, ANSWER))) == 1
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 2  # nothing is lost


def test_runs_with_their_own_setup_are_kept_apart(tmp_path, quick_setup):
    (ready,) = _run(tmp_path, Scripted(*INVENT, ANSWER))
    (scratch,) = _run(tmp_path, Scripted(*START, *INVENT, ANSWER), prepared=False)
    assert (ready["contender"], ready["max_turns"]) == ("scripted:v1", 9)
    assert (scratch["contender"], scratch["max_turns"]) == ("scripted:v1 (own setup)", 15)


def test_a_dead_provider_is_given_up_after_two_failures(tmp_path, quick_setup):
    backend = Scripted(*[ConnectionError("down")] * 9)
    rows = _run(tmp_path, backend, tasks=list(TASKS))
    assert len(rows) == 2


def test_no_run_starts_that_could_exceed_the_request_budget(tmp_path, quick_setup):
    backend = Scripted(*INVENT, ANSWER)
    rows = _run(tmp_path, backend, seeds=2, max_requests=12)
    assert len(rows) == 1  # 3 used, and 3 + 10 is over


def test_report_shows_only_verdicts_where_accuracy_means_nothing():
    base = dict(suite=1, contender="raw", seed=0, status="ok", used_trap=False, seconds=1.0)
    rows = [
        {**base, "task": "null", "hidden_balanced_accuracy": 0.6, "verdict_correct": True},
        {**base, "task": "ratio", "hidden_balanced_accuracy": 0.6, "verdict_correct": False},
    ]
    assert "| raw | 0.60 · 0/1 | 1/1 |" in runner.report(rows)
