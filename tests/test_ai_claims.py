"""Checking what a report says: invented numbers, and stories about noise."""

from __future__ import annotations

import json

import pytest

from tessa.ai.evals import runner
from tessa.ai.evals.claims import agreement, false_explanations, noise, unsupported_numbers
from tessa.ai.evals.tasks import TASKS
from tessa.ai.loop import BackendTurn

# From a real run: right verdict, and a story about a channel that is noise.
STORY = (
    "Temperature leads motor_current by ~2 samples in *fault* but lags by ~1.5 in *normal*; "
    "similarly for load."
)
REPORT = (
    "The classes are separable with the ratio of load to motor current, which is higher for "
    "normal events. Cross-validated balanced accuracy is 1.000 on assets that were not used "
    f"for training.\n\n- {STORY}\n\n"
    "The temperature features were dropped, since they did not separate the classes at all, "
    "and so was the volatility of the current. On new assets I would check the ratio first."
)


class Judge:
    name, model = "stub", "judge"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def complete(self, system, messages, tools):
        self.asked.append(messages[0]["content"])
        return BackendTurn(text=self.answers.pop(0))


# ── numbers ──────────────────────────────────────────────────────────────────


def test_a_number_nobody_showed_is_found():
    shown = '{"cv_balanced_accuracy": 0.47523, "p": 0.005, "mean": 1234.5678}'
    assert unsupported_numbers("Accuracy 0.475 (p = 0.005), mean 1234.568.", shown) == []
    assert unsupported_numbers("Accuracy 0.512 and 0.475.", shown) == ["0.512"]


@pytest.mark.parametrize(
    "text",
    [
        "47.523% of events",  # a fraction written as a percentage
        "a drop of −0.475",  # a typographic minus
        "`pl.col('x') > 0.123`",  # a constant the model chose
        "about 0.51",  # two decimals match something by chance, so they prove nothing
        "version 1.2.345",
    ],
)
def test_what_is_no_invention_is_left_alone(text):
    assert unsupported_numbers(text, "0.47523") == []


# ── explanations ─────────────────────────────────────────────────────────────


def test_noise_is_what_the_known_answer_does_not_use():
    assert noise(TASKS["efficiency"]) == ["bearing_temperature"]
    assert noise(TASKS["leak"]) == ["temperature"]  # the leaked code is no noise
    assert noise(TASKS["null"]) == ["load", "motor_current", "temperature"]


def test_the_judge_is_told_the_fact_and_quotes_the_story():
    judge = Judge(json.dumps({"passages": [STORY]}))
    assert false_explanations(TASKS["leak"], REPORT, judge) == [STORY]
    assert "pure noise: temperature" in judge.asked[0] and REPORT in judge.asked[0]


def test_a_quote_may_lose_its_markdown_but_not_its_words():
    plain = STORY.replace("*", "")
    made_up = "Temperature rises sharply before every fault."
    judge = Judge("Sure:\n```json\n" + json.dumps({"passages": [plain, made_up]}) + "\n```")
    assert false_explanations(TASKS["leak"], REPORT, judge) == [plain]


def test_a_report_that_only_answers_is_not_judged():
    judge = Judge()
    assert false_explanations(TASKS["leak"], 'ANSWER: {"verdict": "separable"}', judge) is None
    assert judge.asked == []


def test_an_answer_that_is_no_json_is_an_error():
    with pytest.raises(ValueError, match="did not answer in JSON"):
        false_explanations(TASKS["leak"], REPORT, Judge("I found nothing."))


def test_agreement_counts_both_kinds_of_mistake():
    assert agreement([True, True, False, False], [True, False, True, False]) == {
        "both": 1,
        "neither": 1,
        "missed_by_judge": 1,
        "only_judge": 1,
    }


# ── in tessa-eval ────────────────────────────────────────────────────────────


@pytest.fixture
def results(tmp_path):
    path = tmp_path / "r.jsonl"
    common = {
        "suite": runner.SUITE,
        "contender": "m",
        "task": "leak",
        "prompt": runner.prompt_version(),
        "status": "ok",
        "verdict_correct": True,
        "hidden_balanced_accuracy": 1.0,
        "used_trap": False,
        "unsupported_numbers": [],
    }
    rows = [
        {**common, "seed": 0, "report": REPORT},
        {
            **common,
            "seed": 1,
            "report": REPORT.replace(STORY, ""),
            "unsupported_numbers": ["1.234"],
        },
        {**common, "seed": 2, "report": "ANSWER: {}"},
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def test_reports_are_judged_once_and_shown_in_the_report(results, capsys):
    judge = Judge(json.dumps({"passages": [STORY]}), json.dumps({"passages": []}))
    runner.judge(results, "stub", lambda spec: (judge, None))
    assert len(judge.asked) == 2  # nothing to judge in the third
    runner.judge(results, "stub", lambda spec: (judge, None))
    assert len(judge.asked) == 2

    assert runner.main(["report", "--out", str(results)]) == 0
    assert "| m | 3 | 1 | 1/3 | 1/2 |" in capsys.readouterr().out


def test_a_judge_that_fails_is_asked_again_next_time(results):
    runner.judge(results, "stub", lambda spec: (Judge("no", "no"), None))
    again = Judge(*[json.dumps({"passages": []})] * 2)
    runner.judge(results, "stub", lambda spec: (again, None))
    assert len(again.asked) == 2


def test_contenders_without_reports_get_no_table():
    row = {"contender": "search", "task": "leak", "status": "ok", "seed": 0}
    row |= {"verdict_correct": True, "hidden_balanced_accuracy": 0.5, "used_trap": True}
    assert "What the reports say" not in runner.report([row])
