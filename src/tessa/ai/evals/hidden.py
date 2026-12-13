"""Changes hidden in real turbine data: can a contender find them without labels?

The recordings are Wind Farm A of CARE to Compare (see
:mod:`tessa.examples.wind_turbines`): five turbines, nearly two years. Each dataset gets
one change, at a place drawn from the seed, and the question is which turbine changed,
when, and in what. Two things make it a test of judgement:

* Load and weather move a temperature by tens of degrees, the fault by two to five.
* A fault warms what is near it. Explaining the bearing by the oil of the same gearbox,
  which predicts it best, explains the fault away.

The data has changes of its own (a coil that ran 11 degrees cooler from one week to the
next), so findings beyond the planted one are counted but not held against anybody.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from contextlib import chdir
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import polars as pl

from tessa.ai.evals.claims import unsupported_numbers
from tessa.config import Config
from tessa.dataset.builder import EventFrames, build
from tessa.dataset.regular import regular_windows
from tessa.features import FeatureRegistry, make_residual, to_period
from tessa.run import Run

__all__ = ["BASELINES", "TASKS", "Change", "Hidden", "Task", "agent", "generate", "load"]
__all__ += ["parse_claims", "report", "run", "score"]

LOAD, AIR = "grid_power_avg", "ambient_temp_avg"
CHANNELS = [
    LOAD,
    "wind_speed_avg",
    AIR,
    "generator_rpm_avg",
    "pitch_angle_avg",
    "gearbox_bearing_temp_avg",
    "gearbox_oil_temp_avg",
    "gen_bearing_de_temp_avg",
    "gen_bearing_nde_temp_avg",
    "hydraulic_oil_temp_avg",
    "stator_temp_1_avg",
    "transformer_temp_1_avg",
    "busbar_temp_avg",
    "nacelle_temp_avg",
]
RUNNING = pl.col(LOAD) > 0.05  # of rated power
CLAIMS = 5  # how many findings an answer may name


@dataclass(frozen=True)
class Task:
    """A kind of change: how much of its size each channel gets, and its course."""

    name: str
    weeks: int
    channels: dict[str, float]
    sizes: tuple[float, ...]
    ramps: bool = False


TASKS = {
    t.name: t
    for t in (
        Task(
            "hot_gearbox",
            4,
            {"gearbox_bearing_temp_avg": 1.0, "gearbox_oil_temp_avg": 0.6},
            (2, 3, 5),
        ),
        Task("sensor_drift", 8, {"hydraulic_oil_temp_avg": 1.0}, (6, 9, 12), ramps=True),
    )
}


@dataclass(frozen=True)
class Change:
    """What was planted."""

    asset: str
    start: datetime
    end: datetime
    channels: tuple[str, ...]
    size: float


@dataclass(frozen=True)
class Hidden:
    root: Path
    change: Change


Claim = dict[str, Any]  # asset, start, end, channel


def generate(task: Task, seed: int, source: Path, root: Path) -> Hidden:
    """Copy the recordings under ``source`` to ``root`` with one change planted."""
    rng = np.random.default_rng([seed, sum(map(ord, task.name))])
    columns = ["timestamp", *CHANNELS]
    data = {
        folder.name: pl.scan_parquet(folder / "*.parquet")
        .select(columns)
        .collect()
        .sort("timestamp")
        for folder in sorted(source.iterdir())
        if folder.is_dir()
    }
    weeks = {
        a: d.group_by(pl.col("timestamp").dt.truncate("1w").alias("w"))
        .agg(running=RUNNING.sum())
        .filter(pl.col("running") > 200)["w"]
        for a, d in data.items()
    }
    places = []
    for asset, own in weeks.items():
        for start in own:
            span = [start + timedelta(weeks=k) for k in range(task.weeks)]
            others = [sum(w in set(weeks[o]) for o in weeks if o != asset) for w in span]
            if set(span) <= set(own) and min(others) >= 3:
                places.append((asset, start))
    asset, start = sorted(places)[rng.integers(len(places))]
    size = float(task.sizes[seed % len(task.sizes)])
    change = Change(asset, start, start + timedelta(weeks=task.weeks), tuple(task.channels), size)
    ts = pl.col("timestamp")
    course = (ts - change.start) / (change.end - change.start) if task.ramps else pl.lit(1.0)
    inside = (ts >= change.start) & (ts < change.end) & RUNNING
    data[asset] = data[asset].with_columns(
        pl.col(c) + pl.when(inside).then(share * size * course).otherwise(0.0)
        for c, share in task.channels.items()
    )
    for name, frame in data.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        first, last = frame["timestamp"].min(), frame["timestamp"].max()
        frame.write_parquet(root / name / f"scada_{first:%Y%m%d}_{last:%Y%m%d}.parquet")
    return Hidden(root, change)


def score(change: Change, claims: list[Claim]) -> dict[str, Any]:
    """Whether the change is among the first claims, and at which place.

    A claim fits when it names the asset and a channel that was changed, and its period
    and the true one share at least half of the longer one, or of 2 weeks of slack.
    """
    for place, claim in enumerate(claims[:CLAIMS], start=1):
        try:
            start, end = (pd.Timestamp(claim[k]).to_pydatetime() for k in ("start", "end"))
        except (KeyError, ValueError, TypeError):
            continue
        shared = min(end, change.end) - max(start, change.start)
        longer = max(end - start, change.end - change.start)
        named = str(claim.get("channel", ""))
        if (
            str(claim.get("asset")) == change.asset
            and any(named.startswith(c) for c in change.channels)
            and shared >= longer / 2 - timedelta(weeks=1)
            and shared > timedelta(0)
        ):
            return {"found": True, "place": place, "n_claims": len(claims)}
    return {"found": False, "place": None, "n_claims": len(claims)}


# ── without AI ───────────────────────────────────────────────────────────────


def _weeks(data: Hidden) -> tuple[Config, EventFrames]:
    cfg = Config(data_root=data.root)
    return cfg, build(regular_windows(cfg, "1w"), cfg)


def _claims(cfg: Config, table: pl.DataFrame, features: list[str]) -> list[Claim]:
    found = Run(table, cfg=cfg).deviations(features=features).frames["findings"]
    return [
        {"asset": f.asset_id, "start": f.start, "end": f.end, "channel": f.feature}
        for f in found.itertuples()
    ]


def anomaly(data: Hidden) -> list[Claim]:
    """The weeks that the anomaly ensemble ranks highest, on plain means."""
    cfg, events = _weeks(data)
    table = to_period(events, cfg, aggregators=["mean"], feature_registry=FeatureRegistry())
    result = Run(table, cfg=cfg).anomaly()
    scores = result.frames["scores"]
    rows = table.select("event_id", "event_start")
    top = scores.assign(i=range(len(scores))).nlargest(CLAIMS, "ensemble")
    starts = dict(rows.iter_rows())
    return [
        {
            "asset": row.asset_id,
            "start": starts[row.event_id],
            "end": starts[row.event_id] + timedelta(weeks=1),
            "channel": result.objects["top_contributors"][row.i][0][0],
        }
        for row in top.itertuples()
    ]


def means(data: Hidden) -> list[Claim]:
    """Deviations of the plain weekly means."""
    cfg, events = _weeks(data)
    table = to_period(events, cfg, aggregators=["mean"], feature_registry=FeatureRegistry())
    return _claims(cfg, table, [f"{c}__mean" for c in CHANNELS])


def _residuals(data: Hidden, drivers: Callable[[str, pl.DataFrame], list[str]]) -> list[Claim]:
    cfg, events = _weeks(data)
    sample = pl.concat(
        lf.filter(RUNNING).select(CHANNELS).gather_every(50).collect() for lf in events.values()
    ).drop_nulls()
    registry = FeatureRegistry()
    for channel in CHANNELS:
        if chosen := drivers(channel, sample):
            make_residual(events, cfg, channel, chosen, where=RUNNING, registry=registry)
    table = to_period(
        events, cfg, sources=registry.names(), aggregators=["mean"], feature_registry=registry
    )
    return _claims(cfg, table, [f"{n}__mean" for n in registry.names()])


def blind(data: Hidden) -> list[Claim]:
    """Every channel explained by the two that predict it best, whatever they are."""

    def best(channel: str, sample: pl.DataFrame) -> list[str]:
        others = [c for c in CHANNELS if c != channel]
        strength = {
            o: abs(sample.select(pl.corr(o, channel, method="spearman")).item()) for o in others
        }
        return sorted(others, key=lambda o: -strength[o])[:2]

    return _residuals(data, best)


def oracle(data: Hidden) -> list[Claim]:
    """Every temperature explained by load and outside air: the choice of an engineer."""
    return _residuals(data, lambda c, _: [LOAD, AIR] if "temp" in c and c != AIR else [])


BASELINES: dict[str, Callable[[Hidden], list[Claim]]] = {
    "anomaly": anomaly,
    "means": means,
    "blind": blind,
    "oracle": oracle,
}


# ── the agent ────────────────────────────────────────────────────────────────

GOAL = (
    "These are 10-minute averages from five wind turbines of one wind farm. Something may "
    "have gone wrong on one of them at some time, for a few weeks. Find out which turbine "
    "changed, when, and in which channel, and what it may mean."
    "\n\nEnd your final report with one line of JSON naming up to "
    f"{CLAIMS} findings, the one most likely to be a real problem first. `channel` is the raw "
    "channel:\n"
    'ANSWER: {"findings": [{"asset": "...", "start": "YYYY-MM-DD", "end": "YYYY-MM-DD", '
    '"channel": "..."}]}'
)


def parse_claims(text: str) -> list[Claim] | None:
    """The findings after the last ``ANSWER:``, or ``None`` without a readable answer."""
    start = text.find("{", text.rfind("ANSWER"))
    if "ANSWER" not in text or start < 0:
        return None
    try:
        answer, _ = json.JSONDecoder().raw_decode(text[start:])
        return [c for c in answer["findings"] if isinstance(c, dict)]
    except (ValueError, KeyError, TypeError):
        return None


def agent(
    data: Hidden, backend: Any, max_turns: int, context_tokens: int | None = None
) -> tuple[list[Claim] | None, dict[str, Any]]:
    """Let a model look for the change with the tools of ``tessa-agent``."""
    from tessa.ai.evals.contenders import _Metered
    from tessa.ai.loop import run_loop
    from tessa.ai.prepare import prepare
    from tessa.ai.prompts import opening_message, system_prompt
    from tessa.ai.session import drop_session, get_session, list_sessions

    metered = _Metered(backend)
    shown: list[str] = []
    failure: list[str] = []
    calls = {"tool_calls": 0, "tool_errors": 0}

    def on_event(kind: str, payload: dict) -> None:
        if kind == "result":
            calls["tool_calls"] += 1
            calls["tool_errors"] += bool(payload["failed"])
            shown.append(payload["payload"])
        elif kind == "error":
            failure.append(payload["message"])

    before = set(list_sessions())
    with chdir(data.root.parent):
        where = data.root.name
        opening = opening_message(GOAL, where, None, prepare(where, None), max_turns)
        result = run_loop(
            metered,
            system_prompt(labelled=False),
            opening,
            max_turns=max_turns,
            context_tokens=context_tokens,
            on_event=on_event,
        )
    residuals = []
    for session_id in set(list_sessions()) - before:
        residuals += [e.expression for e in get_session(session_id).ledger if e.kind == "residual"]
        drop_session(session_id)
    stats: dict[str, Any] = {
        "requests": metered.requests,
        "input_tokens": metered.input_tokens,
        "output_tokens": metered.output_tokens,
        "cost": metered.cost,
        "stopped": result.stopped_because,
        "report": result.final_text,
        "unsupported_numbers": unsupported_numbers(result.final_text, " ".join([opening, *shown])),
        "residuals": residuals,
        **calls,
    }
    if failure:
        stats["error"] = failure[-1][:500]
    return parse_claims(result.final_text), stats


# ── running and reporting ────────────────────────────────────────────────────

# Raise when a change to the tasks makes earlier results incomparable.
SUITE = "hidden-1"


def prompt_version() -> str:
    """Identifies what the model is told."""
    from tessa.ai.loop import TURNS_LEFT
    from tessa.ai.prompts import system_prompt
    from tessa.ai.schemas import tool_schemas

    told = system_prompt(labelled=False) + GOAL + TURNS_LEFT
    told += json.dumps(tool_schemas(), sort_keys=True)
    return hashlib.sha256(told.encode()).hexdigest()[:8]


def load(path: Path) -> list[dict[str, Any]]:
    """The rows that can be compared with a run made now."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    current = prompt_version()
    return [r for r in rows if r["suite"] == SUITE and r.get("prompt", current) == current]


def run(
    contenders: list[str],
    tasks: list[str],
    seeds: int,
    source: Path,
    out: Path,
    backend_for: Callable[[str], tuple[Any, int | None]],
    max_turns: int = 12,
    first_seed: int = 0,
) -> list[dict[str, Any]]:
    """Run what is missing from ``out`` and append it. Returns the new rows."""
    done = {(r["contender"], r["task"], r["seed"]) for r in load(out) if "error" not in r}
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in contenders:
        backend, window = (None, None) if spec in BASELINES else backend_for(spec)
        name = spec if backend is None else f"{backend.name}:{backend.model}"
        failures = 0
        for seed in range(first_seed, first_seed + seeds):
            for task in tasks:
                if (name, task, seed) in done or failures == 2:
                    continue  # after two failures the provider is down or the quota used up
                row: dict[str, Any] = {
                    "suite": SUITE,
                    "contender": name,
                    "task": task,
                    "seed": seed,
                }
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                    data = generate(TASKS[task], seed, source, Path(tmp) / "data")
                    started = time.perf_counter()
                    if backend is None:
                        claims, stats = BASELINES[spec](data), {}
                    else:
                        claims, stats = agent(data, backend, max_turns, window)
                        row |= {"prompt": prompt_version(), "max_turns": max_turns}
                row |= {"seconds": round(time.perf_counter() - started, 1), **stats}
                row |= {"size": data.change.size, "answered": claims is not None}
                row |= score(data.change, claims or [])
                row |= {"planted": asdict(data.change), "claims": (claims or [])[:CLAIMS]}
                failures = failures + 1 if "error" in row else 0
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                rows.append(row)
                place = f"found, place {row['place']}" if row["found"] else "not found"
                note = f" (API error: {row['error'][:120]})" if "error" in row else ""
                print(
                    f"  {name} {task} #{seed} (+{row['size']:g}): {place}, "
                    f"{row['n_claims']} findings, {row['seconds']:.0f}s{note}",
                    flush=True,
                )
    return rows


def report(rows: list[dict[str, Any]]) -> str:
    """How often each contender found the change, by task and size, as markdown."""
    rows = [r for r in rows if "error" not in r]
    cells = sorted({(r["task"], r["size"]) for r in rows})
    header = ["contender", *(f"{t} +{s:g}" for t, s in cells), "found", "found first", "cost"]
    lines = [header, ["---"] * len(header)]
    for contender in dict.fromkeys(r["contender"] for r in rows):
        runs = [r for r in rows if r["contender"] == contender]
        line = [contender]
        for cell in cells:
            own = [r["found"] for r in runs if (r["task"], r["size"]) == cell]
            line.append(f"{sum(own)}/{len(own)}" if own else "–")
        costs = [r["cost"] for r in runs if r.get("cost") is not None]
        line.append(f"{sum(r['found'] for r in runs)}/{len(runs)}")
        line.append(f"{sum(r['place'] == 1 for r in runs)}/{len(runs)}")
        line.append(f"${sum(costs):.2f}" if costs else "–")
        lines.append(line)
    table = "\n".join("| " + " | ".join(line) + " |" for line in lines)
    return f"The planted change is among the first {CLAIMS} findings\n\n{table}"
