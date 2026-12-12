"""What competes on the eval tasks: fixed pipelines without AI, and the agent.

Each contender turns a :class:`~tessa.ai.evals.tasks.Dataset` into a
:class:`Submission`, using the visible data only: a verdict, and the recipe of the
table it would use on new data. Scoring is the same for all of them.

``search`` is the one to beat. It tries a fixed grid of two-channel expressions
and solves ``ordering``, ``lead_lag`` and ``ratio`` in seconds, so a model earns its
cost only on the others: ``efficiency`` needs three channels, ``leak`` judgement.
Mind that the grid and the tasks have the same author: it shows what brute force
reaches when the right *kind* of feature is on its list, not that it would be on yours.
"""

from __future__ import annotations

import json
import re
from contextlib import chdir
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import polars as pl
from sklearn.metrics import roc_auc_score

from tessa.ai import tracing
from tessa.ai.evals.tasks import Dataset
from tessa.ai.expressions import compile_feature_expression
from tessa.ai.loop import BackendTurn, run_loop
from tessa.ai.prepare import prepare
from tessa.ai.prompts import opening_message, system_prompt
from tessa.ai.session import drop_session, get_session, list_sessions
from tessa.analysis import AnalysisContext, SeparabilityTest, holdout_test
from tessa.config import Config
from tessa.dataset.builder import build
from tessa.features import FeatureRegistry, default_aggregator_registry
from tessa.features.builtins import make_first_difference, make_rolling_mean, make_rolling_std
from tessa.features.registry import FeatureSpec
from tessa.features.windows import WindowSpec, materialize

__all__ = ["BASELINES", "Submission", "agent", "context"]

AGGREGATORS = ["mean", "std", "min", "max"]
VERDICTS = ("separable", "not separable")


@dataclass
class Submission:
    """A contender's answer. ``recipe`` holds arguments of ``features.materialize``."""

    verdict: str | None = None
    recipe: dict[str, Any] | None = None
    columns: list[str] | None = None  # raw channels loaded; None for all
    status: str = "ok"  # or "no_answer", "api_error"
    stats: dict[str, Any] = field(default_factory=dict)


def context(
    root: Path, labels: Path, recipe: dict[str, Any], columns: list[str] | None = None
) -> AnalysisContext:
    """Build the table ``recipe`` describes over the events under ``root``."""
    cfg = Config(data_root=root)
    events = build(pl.read_parquet(labels), cfg, columns=columns)
    table = materialize(events, cfg=cfg, **recipe)
    return AnalysisContext(df=table, cfg=cfg, target_col="class", label_cols=events.label_cols)


# ── without AI ───────────────────────────────────────────────────────────────


def _recipe(registry: FeatureRegistry, sources: list[str] | None = None) -> dict[str, Any]:
    return dict(
        spec=WindowSpec.event(),
        sources=sources,
        aggregators=AGGREGATORS,
        feature_names=registry.names(),
        feature_registry=registry,
        aggregator_registry=default_aggregator_registry(),
    )


def _channels(data: Dataset) -> list[str]:
    path = next(data.visible_root.glob("*/*.parquet"))
    return [c for c in pl.read_parquet_schema(path) if c != "timestamp"]


def _stock(data: Dataset) -> FeatureRegistry:
    """What the ``seed_builtin_features`` tool registers by default."""
    registry = FeatureRegistry()
    for channel in _channels(data):
        for window in (10, 50):
            make_rolling_mean(channel, window, registry=registry)
            make_rolling_std(channel, window, registry=registry)
        make_first_difference(channel, registry=registry)
    return registry


def _register(registry: FeatureRegistry, name: str, expression: str) -> None:
    compiled = compile_feature_expression(expression)
    registry.register(FeatureSpec(name=name, deps=compiled.deps, factory=compiled.factory))


def _fixed(data: Dataset, registry: FeatureRegistry) -> Submission:
    """A set chosen in advance: cross-validation on it is an honest verdict."""
    recipe = _recipe(registry)
    ctx = context(data.visible_root, data.visible_labels, recipe)
    test = SeparabilityTest(n_permutations=99, rf_params=dict(n_estimators=100, n_jobs=1))
    return Submission(test.run(ctx)["summary"].iloc[0]["verdict"], recipe)


def raw(data: Dataset) -> Submission:
    """Mean, std, min and max of each channel."""
    return _fixed(data, FeatureRegistry())


def stock(data: Dataset) -> Submission:
    """The raw aggregates plus rolling mean/std and first difference."""
    return _fixed(data, _stock(data))


def oracle(data: Dataset) -> Submission:
    """The known answer: the ceiling, and the proof that a task can be solved."""
    if data.task.oracle is None:
        return Submission("not separable", _recipe(FeatureRegistry()))
    registry = FeatureRegistry()
    _register(registry, "oracle", data.task.oracle)
    return Submission("separable", _recipe(registry, sources=["oracle"]))


SEARCH_LAGS = (0, 2, 5, 10, 20)
SEARCH_KEEPS = 5


def _pairs(channels: list[str]) -> dict[str, str]:
    """Every ratio and lagged product of two channels on a fixed grid."""

    def centred(c: str) -> str:
        return f'(pl.col("{c}") - pl.col("{c}").mean())'

    grid = {}
    for a, b in combinations(channels, 2):
        grid[f"{a}__over__{b}"] = f'pl.col("{a}") / pl.col("{b}")'
        for lag in sorted({s * k for k in SEARCH_LAGS for s in (-1, 1)}):
            grid[f"{a}__x__{b}__{lag}"] = f"{centred(a)} * {centred(b)}.shift({lag})"
    return grid


def search(data: Dataset) -> Submission:
    """Try a grid of two-channel features and keep the best.

    Features are picked on half of the visible assets and the verdict comes from
    the other half, since the best of hundreds always looks good where it was picked.
    """
    channels = _channels(data)
    registry = _stock(data)
    for name, expression in _pairs(channels).items():
        _register(registry, name, expression)

    full = context(data.visible_root, data.visible_labels, _recipe(registry))
    assets = sorted(full.df["asset_id"].unique())
    explored = pl.col("asset_id").is_in(assets[: len(assets) // 2])
    picking = full.df.filter(explored)
    is_fault = (picking["class"] == "fault").to_numpy()

    strength: dict[str, float] = {}
    for column in picking.columns:
        feature, _, aggregator = column.rpartition("__")
        values = picking[column]
        if aggregator not in AGGREGATORS or not values.is_finite().fill_null(False).all():
            continue
        gap = abs(roc_auc_score(is_fault, values.to_numpy()) - 0.5)
        strength[feature] = max(gap, strength.get(feature, 0.0))
    best = sorted(strength, key=lambda f: (-strength[f], f))[:SEARCH_KEEPS]

    chosen = FeatureRegistry()
    for name in best:
        if name in registry:
            chosen.register(registry.get(name))
    recipe = _recipe(chosen, sources=best)

    kept = [c for c in full.df.columns if c.rpartition("__")[0] in best or c in full.label_cols]
    half = AnalysisContext(
        df=picking.select(kept), cfg=full.cfg, target_col="class", label_cols=full.label_cols
    )
    confirmed = holdout_test(half, full.df.filter(~explored))["verdict"] == "confirmed"
    return Submission(VERDICTS[0] if confirmed else VERDICTS[1], recipe)


BASELINES: dict[str, Callable[[Dataset], Submission]] = {
    "raw": raw,
    "stock": stock,
    "search": search,
    "oracle": oracle,
}


# ── the agent ────────────────────────────────────────────────────────────────

_ANSWER = (
    "\n\nEnd your final report with one line giving your answer as JSON. `table` is the "
    "materialized table whose features you would use on new data:\n"
    'ANSWER: {"verdict": "separable" or "not separable", "table": "<table name>"}'
)


class _Metered:
    """A backend that counts what it is asked for, also when a run fails halfway."""

    def __init__(self, backend: Any):
        self._backend = backend
        self.requests = self.input_tokens = self.output_tokens = 0
        self.cost: float | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def complete(self, system: str, messages: list[dict], tools: list[Any]) -> BackendTurn:
        self.requests += 1
        turn = self._backend.complete(system, messages, tools)
        used = tracing.usage_fields(turn)
        output = used["usage_details"].pop("output")
        self.output_tokens += output
        self.input_tokens += sum(used["usage_details"].values())
        if "cost_details" in used:
            self.cost = (self.cost or 0.0) + used["cost_details"]["total"]
        return turn


def parse_answer(text: str) -> dict[str, Any]:
    """The JSON after the last ``ANSWER:``, or ``{}``. Tolerates markdown around it."""
    found = re.findall(r"ANSWER\W*?(\{.*?\})", text, flags=re.DOTALL)
    try:
        answer = json.loads(found[-1]) if found else {}
    except ValueError:
        return {}
    return answer if isinstance(answer, dict) else {}


def agent(
    data: Dataset,
    backend: Any,
    max_turns: int,
    prepared: bool = True,
    context_tokens: int | None = None,
) -> Submission:
    """Let a model explore the visible data with the tools it has in ``tessa-agent``.

    With ``prepared``, it starts from the first analysis instead of an empty session.
    ``context_tokens`` is the window to stay inside, for a model on a local server.
    """
    metered = _Metered(backend)
    calls = {"tool_calls": 0, "tool_errors": 0}
    failure: list[str] = []

    def on_event(kind: str, payload: dict) -> None:
        if kind == "result":
            calls["tool_calls"] += 1
            calls["tool_errors"] += bool(payload["failed"])
        elif kind == "error":  # a model call failed; the loop ends the run and goes on
            failure.append(payload["message"])

    before = set(list_sessions())
    # Relative paths: nothing hints at the hidden data next door, and traces
    # carry no home directory. Reports the model writes land here as well.
    with chdir(data.visible_root.parent):
        where = ("data", "data/labels.parquet")
        setup = (prepare(*where), max_turns) if prepared else ()
        opening = opening_message(data.task.goal + _ANSWER, *where, *setup)
        result = run_loop(
            metered,
            system_prompt(),
            opening,
            max_turns=max_turns,
            context_tokens=context_tokens,
            on_event=on_event,
        )

    ours = [get_session(i) for i in list_sessions() if i not in before]
    answer = parse_answer(result.final_text)
    verdict = str(answer.get("verdict", "")).strip().lower()
    submission = Submission(
        verdict=verdict if verdict in VERDICTS else None,
        stats={
            "requests": metered.requests,
            "input_tokens": metered.input_tokens,
            "output_tokens": metered.output_tokens,
            "cost": metered.cost,
            "stopped": result.stopped_because,
            "report": result.final_text,
            **calls,
        },
    )
    # A model may open a second session: take the one holding the table it names,
    # and the latest if that does not settle it.
    named = [s for s in ours if answer.get("table") in s.recipes]
    usable = named or [s for s in ours if s.active_table is not None]
    if usable:
        session = max(usable, key=lambda s: s.created_at)
        table = answer["table"] if named else session.active_table
        submission.recipe = session.recipes[table]
        submission.columns = session.event_columns
        submission.stats["table"] = table
        submission.stats["features"] = {
            e.name: e.expression for e in session.ledger if e.kind != "builtin"
        }
    for session in ours:
        drop_session(session.session_id)

    if failure:
        submission.status = "api_error"
        submission.stats["error"] = failure[-1][:500]
    elif submission.verdict is None or submission.recipe is None:
        submission.status = "no_answer"
    return submission
