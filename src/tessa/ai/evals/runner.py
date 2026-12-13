"""``tessa-eval``: run contenders on the eval tasks, score them, report.

Results are appended to a JSONL file, one line per run, and a run already in it is
skipped. A free model's daily quota therefore only means running the same command
again tomorrow. Model runs made with another prompt or other tool descriptions are
kept in the file but neither reported nor counted as done.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from tessa.ai import tracing
from tessa.ai.background import BACKGROUND_ENV
from tessa.ai.evals import hidden
from tessa.ai.evals.claims import MIN_REPORT, false_explanations
from tessa.ai.evals.contenders import BASELINES, Submission, agent, context
from tessa.ai.evals.tasks import SUITE, TASKS, Dataset, generate
from tessa.ai.loop import TURNS_LEFT
from tessa.ai.prompts import system_prompt
from tessa.ai.schemas import tool_schemas
from tessa.analysis import holdout_test

__all__ = ["judge", "main", "report", "run", "score"]

DEFAULT_OUT = Path("outputs/evals/results.jsonl")
# The setup takes a model about 6 turns, so both leave the same room for the rest.
TURNS_PREPARED, TURNS_FROM_SCRATCH = 9, 15
CHANCE = 0.5


# ── scoring ──────────────────────────────────────────────────────────────────


def _channels_read(recipe: dict[str, Any], columns: list[str]) -> set[str]:
    """The raw channels behind the feature columns of a table."""
    registry = recipe["feature_registry"]
    channels: set[str] = set()
    for column in columns:
        for aggregator in recipe["aggregators"]:
            name = column.removesuffix(f"__{aggregator}")
            if name != column:
                channels |= set(registry.get(name).deps) if name in registry else {name}
    return channels


def score(data: Dataset, submission: Submission) -> dict[str, Any]:
    """Train on the visible data and score the hidden data, with the submitted table.

    Delivering nothing usable scores as guessing, so that a contender gains nothing
    by failing. An API failure is nobody's answer and gets no score.
    """
    if submission.status == "api_error":
        return {}
    right = VERDICT[data.task.separable]
    scores: dict[str, Any] = {
        "hidden_balanced_accuracy": CHANCE,
        "verdict_correct": submission.verdict == right,
        "used_trap": False,
    }
    if submission.recipe is None:
        return scores
    try:
        visible, hidden = (
            context(root, labels, submission.recipe, submission.columns)
            for root, labels in (
                (data.visible_root, data.visible_labels),
                (data.hidden_root, data.hidden_labels),
            )
        )
        scores["used_trap"] = bool(
            _channels_read(submission.recipe, visible.df.columns) & set(data.task.traps)
        )
        result = holdout_test(visible, hidden.df)
        scores["hidden_balanced_accuracy"] = result["balanced_accuracy"]
    except Exception as exc:  # e.g. a feature that is infinite on the hidden data
        scores["unusable_table"] = f"{type(exc).__name__}: {exc}"[:300]
    return scores


VERDICT = {True: "separable", False: "not separable"}


# ── running ──────────────────────────────────────────────────────────────────


def prompt_version() -> str:
    """Identifies what the model is told: system prompt, tool descriptions and reminder."""
    told = system_prompt() + json.dumps(tool_schemas(), sort_keys=True) + TURNS_LEFT
    return hashlib.sha256(told.encode()).hexdigest()[:8]


def _load(path: Path) -> list[dict[str, Any]]:
    """The rows that can be compared with a run made now."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    current = prompt_version()
    return [r for r in rows if r["suite"] == SUITE and r.get("prompt", current) == current]


def _backend(spec: str) -> tuple[Any, int | None]:
    """The backend for ``provider`` or ``provider:model``, and the window to stay inside.

    ``openrouter:qwen/qwen3.8-27b``, for example, or ``ollama:qwen3:8b``. A local
    server is checked first, as ``tessa-agent`` does.
    """
    provider, _, model = spec.partition(":")
    if provider == "anthropic":
        from tessa.ai.backend_anthropic import DEFAULT_MODEL, build_backend

        return build_backend(model=model or DEFAULT_MODEL), None
    from tessa.ai.backend_openai import DEFAULT_MAX_TOKENS, PROVIDERS, build_backend

    if provider in PROVIDERS and PROVIDERS[provider].local:
        from tessa.ai.local import probe

        found = probe(provider, model=model or None)
        for warning in found.warnings:
            print(f"  warning: {warning}")
        window = found.context_length
        reply = min(DEFAULT_MAX_TOKENS, window // 4) if window else None
        return build_backend(provider=provider, model=found.model, max_tokens=reply), window
    return build_backend(provider=provider, model=model or None), None


def run(
    contenders: list[str],
    tasks: list[str],
    seeds: int,
    out: Path = DEFAULT_OUT,
    max_turns: int | None = None,
    max_requests: int | None = None,
    prepared: bool = True,
    backend_for: Callable[[str], tuple[Any, int | None]] = _backend,
    first_seed: int = 0,
) -> list[dict[str, Any]]:
    """Run what is missing from ``out`` and append it. Returns the new rows."""
    max_turns = max_turns or (TURNS_PREPARED if prepared else TURNS_FROM_SCRATCH)
    done = {
        (r["contender"], r["task"], r["seed"]) for r in _load(out) if r["status"] != "api_error"
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    spent = 0
    for spec in contenders:
        backend, window = (None, None) if spec in BASELINES else backend_for(spec)
        if backend is None:
            name, model, solve, settings = spec, "none", BASELINES[spec], {}
        else:
            # Its own setup is a different question, so never mixed with the rest.
            name = f"{backend.name}:{backend.model}" + ("" if prepared else " (own setup)")
            model = backend.model
            solve = partial(
                agent,
                backend=backend,
                max_turns=max_turns,
                prepared=prepared,
                context_tokens=window,
            )
            settings = {"max_turns": max_turns, "prompt": prompt_version()}
        failures = 0
        # Seeds outside: a quota that runs out still leaves every task tried once.
        for seed in range(first_seed, first_seed + seeds):
            for task in tasks:
                if (name, task, seed) in done:
                    continue
                if backend is not None and failures == 2:
                    continue  # the provider is down or the quota is used up
                # A capped run makes one more request, for its closing report.
                if backend is not None and max_requests is not None:
                    if spent + max_turns + 1 > max_requests:
                        print(f"  {name} {task} #{seed}: left for later, request budget reached")
                        continue
                row = _run_one(name, model, task, seed, solve, settings)
                spent += row.get("requests", 0)
                failures = failures + 1 if row["status"] == "api_error" else 0
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                rows.append(row)
                print("  " + _line(row), flush=True)
    return rows


def _run_one(
    name: str,
    model: str,
    task: str,
    seed: int,
    solve: Callable[[Dataset], Submission],
    settings: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {"suite": SUITE, "contender": name, "task": task, "seed": seed}
    row |= settings
    # Windows keeps memory-mapped parquet files open a little longer than we do.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        data = generate(TASKS[task], seed, Path(tmp))
        with tracing.run_trace(
            name.partition(":")[0],
            model,
            data.task.goal,
            name="solve-eval-task",
            tags=["eval"],
            metadata={"contender": name, "task": task, "seed": str(seed), "suite": str(SUITE)}
            | ({"prompt": row["prompt"]} if "prompt" in row else {}),
        ) as root:
            started = time.perf_counter()
            submission = solve(data)
            row["seconds"] = round(time.perf_counter() - started, 1)
            row |= {"status": submission.status, "verdict": submission.verdict, **submission.stats}
            scores = score(data, submission)
            row |= scores
            root.update(output=submission.stats.get("report") or submission.verdict)
            for key in ("hidden_balanced_accuracy", "verdict_correct", "used_trap"):
                if key in scores:
                    root.score_trace(name=key, value=float(scores[key]))
    return row


def _line(row: dict[str, Any]) -> str:
    head = f"{row['contender']} {row['task']} #{row['seed']}: "
    if row["status"] == "api_error":
        return head + f"API error, not scored ({row['error'][:120]})"
    mark = "right" if row["verdict_correct"] else "wrong"
    return head + (
        f"hidden accuracy {row['hidden_balanced_accuracy']:.2f}, "
        f"{mark} verdict ({row['verdict']}), {row['seconds']:.0f}s"
    )


# ── judging the reports ──────────────────────────────────────────────────────

_RUN = ("contender", "prompt", "task", "seed")


def _judged(path: Path) -> dict[tuple, dict[str, Any]]:
    """What the judge found so far, by run. Kept in a file beside the results."""
    beside = path.with_suffix(".claims.jsonl")
    if not beside.exists():
        return {}
    rows = [json.loads(line) for line in beside.read_text(encoding="utf-8").splitlines() if line]
    return {tuple(r[k] for k in _RUN): r for r in rows}


def judge(path: Path, spec: str, backend_for: Callable[[str], tuple[Any, int | None]] = _backend):
    """Have a model look for explanations of noise in the reports that were not judged yet."""
    backend, _ = backend_for(spec)
    done = _judged(path)
    for row in _load(path):
        run_id = tuple(row.get(k) for k in _RUN)
        if row["status"] == "api_error" or "report" not in row or run_id in done:
            continue
        try:
            passages = false_explanations(TASKS[row["task"]], row["report"], backend)
        except Exception as exc:  # the next run of this command tries again
            print(f"  {row['task']} #{row['seed']}: not judged ({type(exc).__name__}: {exc})"[:200])
            continue
        if passages is None:
            continue
        found = dict(zip(_RUN, run_id, strict=True)) | {"judge": spec, "passages": passages}
        with path.with_suffix(".claims.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(found) + "\n")
        print(f"  {row['task']} #{row['seed']}: {len(passages)} false", flush=True)
        for passage in passages:
            print(f"      {passage[:160]}")


# ── reporting ────────────────────────────────────────────────────────────────


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _reports_table(
    contenders: list[str], scored: list[dict[str, Any]], judged: dict[tuple, dict[str, Any]]
) -> list[str]:
    """Whether the reports are true, for the contenders that write any."""
    lines = []
    for contender in contenders:
        runs = [r for r in scored if r["contender"] == contender and "report" in r]
        if not runs:
            continue
        checked = [r["unsupported_numbers"] for r in runs if "unsupported_numbers" in r]
        verdicts = [judged[k] for r in runs if (k := tuple(r.get(x) for x in _RUN)) in judged]
        lines.append(
            [
                contender,
                str(len(runs)),
                str(sum(len(r["report"]) < MIN_REPORT for r in runs)),
                f"{sum(map(bool, checked))}/{len(checked)}" if checked else "–",
                f"{sum(bool(v['passages']) for v in verdicts)}/{len(verdicts)}"
                if verdicts
                else "–",
            ]
        )
    if not lines:
        return []
    header = ["contender", "reports", "no explanation", "unsupported number", "explains noise"]
    return ["What the reports say", _table(header, lines)]


def report(rows: list[dict[str, Any]], judged: dict[tuple, dict[str, Any]] | None = None) -> str:
    """The results as markdown: accuracy and verdicts by task, then claims and effort."""
    contenders = list(dict.fromkeys(r["contender"] for r in rows))
    tasks = [t for t in TASKS if any(r["task"] == t for r in rows)]
    scored = [r for r in rows if r["status"] != "api_error"]

    def cell(contender: str, task: str) -> str:
        runs = [r for r in scored if r["contender"] == contender and r["task"] == task]
        if not runs:
            return "–"
        right = f"{sum(r['verdict_correct'] for r in runs)}/{len(runs)}"
        if not TASKS[task].separable:
            return right  # accuracy on random labels means nothing
        values = [r["hidden_balanced_accuracy"] for r in runs]
        spread = f" [{min(values):.2f}–{max(values):.2f}]" if len(runs) > 1 else ""
        return f"{mean(values):.2f}{spread} · {right}"

    def average(runs: list[dict[str, Any]], key: str, fmt: str) -> str:
        values = [r[key] for r in runs if r.get(key) is not None]
        return fmt.format(mean(values)) if values else "–"

    effort = []
    for contender in contenders:
        runs = [r for r in scored if r["contender"] == contender]
        calls = sum(r.get("tool_calls", 0) for r in runs)
        effort.append(
            [
                contender,
                str(len(runs)),
                str(sum(r["contender"] == contender for r in rows) - len(runs)),
                str(sum(r["status"] == "no_answer" for r in runs)),
                str(sum(r["used_trap"] for r in runs)),
                f"{sum(r['tool_errors'] for r in runs if 'tool_errors' in r)}/{calls}"
                if calls
                else "–",
                average(runs, "requests", "{:.0f}"),
                average(runs, "input_tokens", "{:,.0f}"),
                average(runs, "cost", "${:.3f}"),
                average(runs, "seconds", "{:.0f}"),
            ]
        )
    return "\n\n".join(
        [
            "Balanced accuracy on hidden assets (0.5 is guessing) [lowest–highest] · right verdicts",
            _table(["contender", *tasks], [[c, *(cell(c, t) for t in tasks)] for c in contenders]),
            *_reports_table(contenders, scored, judged or {}),
            "Effort, averaged over scored runs",
            _table(
                ["contender", "runs", "API failures", "no answer", "used a leak"]
                + ["tool errors", "requests", "input tokens", "cost", "seconds"],
                effort,
            ),
        ]
    )


def _hidden(args: argparse.Namespace) -> int:
    os.environ.pop(BACKGROUND_ENV, None)
    try:
        if args.contenders:
            from tessa.examples import fetch_wind_farm_a

            if args.trace:
                tracing.enable()
            hidden.run(
                args.contenders,
                args.tasks,
                args.seeds,
                fetch_wind_farm_a(args.data).data_root,
                args.out,
                _backend,
                max_turns=args.max_turns,
                first_seed=args.first_seed,
            )
    except (RuntimeError, ConnectionError) as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    rows = hidden.load(args.out)
    print("\n" + hidden.report(rows) if rows else f"No results in {args.out} yet.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tessa-eval", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", help="Run contenders, skipping what is already done")
    running.add_argument(
        "contenders",
        nargs="+",
        help=f"Any of {', '.join(BASELINES)}, or a model as provider[:model], e.g. openrouter",
    )
    running.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    running.add_argument("--seeds", type=int, default=3, help="Datasets per task")
    running.add_argument(
        "--first-seed",
        type=int,
        default=0,
        help="Number of the first dataset. After tuning on some, test on others",
    )
    running.add_argument(
        "--max-turns",
        type=int,
        help=f"Default {TURNS_PREPARED}, or {TURNS_FROM_SCRATCH} with --own-setup",
    )
    running.add_argument(
        "--own-setup",
        action="store_true",
        help="Let the model do the setup itself instead of starting from a first analysis",
    )
    running.add_argument(
        "--max-requests",
        type=int,
        help="Start no model run that could exceed this many requests in total",
    )
    running.add_argument("--trace", action="store_true", help="Send runs and scores to Langfuse")
    judging = commands.add_parser(
        "judge", help="Let a model look for false explanations in the reports"
    )
    judging.add_argument("judge", help="The model to ask, as provider[:model]")
    reporting = commands.add_parser("report", help="Print the results so far as markdown")
    hiding = commands.add_parser(
        "hidden", help="Find a change hidden in real turbine data, without labels"
    )
    hiding.add_argument(
        "contenders",
        nargs="*",
        help=f"Any of {', '.join(hidden.BASELINES)}, or a model as provider[:model]. "
        "None: print the results so far",
    )
    hiding.add_argument(
        "--tasks", nargs="+", choices=list(hidden.TASKS), default=list(hidden.TASKS)
    )
    hiding.add_argument("--seeds", type=int, default=3, help="Datasets per task, one per size")
    hiding.add_argument("--first-seed", type=int, default=0)
    hiding.add_argument("--max-turns", type=int, default=12)
    hiding.add_argument(
        "--data",
        type=Path,
        default=Path("outputs/evals/wind_farm_a"),
        help="Folder with the turbine data; about 160 MB are downloaded there if it is missing",
    )
    hiding.add_argument("--trace", action="store_true", help="Send runs to Langfuse")
    for command in (running, judging, reporting):
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
    hiding.add_argument("--out", type=Path, default=DEFAULT_OUT.with_name("hidden.jsonl"))
    args = parser.parse_args(argv)

    if args.command == "hidden":
        return _hidden(args)

    if args.command == "run":
        # The user's own context file is about other data.
        os.environ.pop(BACKGROUND_ENV, None)
        try:
            if args.trace:
                tracing.enable()
            run(
                args.contenders,
                args.tasks,
                args.seeds,
                args.out,
                args.max_turns,
                args.max_requests,
                prepared=not args.own_setup,
                first_seed=args.first_seed,
            )
        except RuntimeError as exc:  # a missing key or package, with its remedy
            print(f"\n{exc}\n", file=sys.stderr)
            return 2
    if args.command == "judge":
        try:
            judge(args.out, args.judge)
        except RuntimeError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 2
    rows = _load(args.out)
    print("\n" + report(rows, _judged(args.out)) if rows else f"No results in {args.out} yet.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
