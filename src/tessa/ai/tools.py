"""The tool surface exposed to a model (or to a human, or to MCP).

These are plain Python functions. They import no SDK — not ``anthropic``, not
``openai``, not ``mcp`` — so the same implementation backs every driver, and the
whole surface is testable with no network and no credentials.

Conventions, all of which exist because the primary driver is a mid-sized
open-weight model rather than a frontier one:

* Every function returns a JSON-serializable ``dict`` and never raises. Failures
  come back as ``{"error": {"type", "message", "hint", ...}}`` so the model can
  correct itself instead of seeing a traceback.
* Call order is enforced in code, and the error names the next call to make.
* Payloads are truncated and uniformly shaped by :mod:`tessa.ai.render`;
  ``run_analysis`` returns a headline and ``get_result`` pages into the detail.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import os
import textwrap
import typing
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import polars as pl

from tessa.ai import explore, render, tracing
from tessa.ai.background import find_background
from tessa.ai.catalog import (
    UnknownAnalysis,
    analyses_by_rows,
    analysis_entry,
    analysis_names,
    coerce_params,
    compact_catalogue,
    label_free_analyses,
)
from tessa.ai.expressions import ExpressionError, allowlist_reference
from tessa.ai.expressions import compile_aggregator_expression, compile_feature_expression
from tessa.ai.session import AgentSession, FeatureLedgerEntry
from tessa.ai.session import create_session as _new_session
from tessa.ai.session import get_session
from tessa.analysis.base import NullPolicy, Rows
from tessa.config import Config
from tessa.analysis.separability import holdout_test
from tessa.dataset.builder import build as build_events_dict
from tessa.dataset.regular import recording, regular_windows, suggest_window
from tessa.features.aggregates import AggSpec
from tessa.features.builtins import (
    make_constant_counter,
    make_first_difference,
    make_rolling_mean,
    make_rolling_std,
    make_zscore,
)
from tessa.features.registry import FeatureRegistry, FeatureSpec
from tessa.features.residual import make_residual
from tessa.features.windows import WindowSpec, materialize as materialize_frames
from tessa.results.store import ResultStore

_TESSA = Path(__file__).resolve().parents[1]

MAX_COLUMNS = 400

# Best single-feature AUC of a class pair: from here on it separates the pair, or
# at least helps. Below, the pair looks alike under the current features.
SEPARATES, HELPS = 0.95, 0.75
MAX_PREVIEW_ROWS = 5000

# A channel that takes so few values within an event is a code or a state, not a
# measurement. If it also separates the classes, it may be the label in disguise.
FEW_VALUES = 10

# What the exploration tools take at once: enough to compare, small enough to read.
MAX_PROFILED = 25
MAX_COMPARED = 8
MAX_SERIES_EVENTS = 4
MAX_SERIES_VALUES = 2500
SEARCH_AGGREGATORS = ["mean", "std", "min", "max"]

_BUILTIN_KINDS = {
    "roll_mean": make_rolling_mean,
    "roll_std": make_rolling_std,
    "diff1": make_first_difference,
    "zscore": make_zscore,
    "const_count": make_constant_counter,
}
_WINDOWED_KINDS = {"roll_mean", "roll_std", "zscore"}


# ── error plumbing ───────────────────────────────────────────────────────────


class ToolError(Exception):
    """A user-correctable failure, rendered into the error envelope."""

    def __init__(self, kind: str, message: str, hint: str = "", **extra: Any):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.hint = hint
        self.extra = extra

    def payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {"type": self.kind, "message": self.message}
        if self.hint:
            err["hint"] = self.hint
        err.update(self.extra)
        return {"error": err}


def _takes_list(hint: Any) -> bool:
    return typing.get_origin(hint) is list or any(map(_takes_list, typing.get_args(hint)))


def _as_list(value: Any) -> Any:
    """Read a list that was sent as text: ``'["a", "b"]'``, or a bare ``'a'``.

    Open-weight models do this often. Left alone, the string is iterated one
    character at a time and the error names features like ``'['``.
    """
    if not isinstance(value, str):
        return value
    if not value.strip():
        return None
    try:
        parsed = ast.literal_eval(value.strip())
    except (ValueError, SyntaxError):
        return [value]
    return parsed if isinstance(parsed, list) else [value]


def tool(fn: Callable[..., dict]) -> Callable[..., dict]:
    """Wrap a tool so it always returns a payload, never an exception."""
    list_params = {n for n, hint in typing.get_type_hints(fn).items() if _takes_list(hint)}

    def guarded(*args: Any, **kwargs: Any) -> dict:
        kwargs = {k: _as_list(v) if k in list_params else v for k, v in kwargs.items()}
        try:
            return fn(*args, **kwargs)
        except ToolError as exc:
            return exc.payload()
        except UnknownAnalysis as exc:
            return ToolError(
                "UnknownAnalysis", str(exc).strip("'"), valid=analysis_names()
            ).payload()
        except ExpressionError as exc:
            return ToolError(
                "ExpressionError",
                str(exc),
                "Call list_capabilities to see the allowed functions and methods.",
            ).payload()
        except KeyError as exc:
            return ToolError("NotFound", str(exc).strip("'")).payload()
        except ValueError as exc:
            return ToolError("InvalidArgument", str(exc)).payload()
        except Exception as exc:  # last resort — never leak a traceback
            return ToolError(type(exc).__name__, str(exc)).payload()

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        # Traced here rather than in call_tool, so MCP clients and notebooks,
        # which call the functions directly, are covered too.
        arguments = {"args": args, **kwargs} if args else kwargs
        with tracing.observe(fn.__name__, as_type="tool", input=arguments) as obs:
            payload = guarded(*args, **kwargs)
            obs.update(output=payload, **tracing.failure_fields(payload))
        return payload

    return wrapper


def _session(session_id: str) -> AgentSession:
    return get_session(session_id)


def _inside(root: str | Path, target: str | Path, what: str) -> Path:
    """``target`` below ``root``, refusing anything that leads out of it.

    The arguments come from a model, which may be confused or steered by text it read
    in the data, so it must not reach the user's other files.
    """
    base = Path(root).resolve()
    resolved = (base / target).resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ToolError(
            "InvalidArgument",
            f"{what} {str(target)!r} is outside {str(base)!r}.",
            "Use a relative name without '..'.",
        )
    return Path(root) / target  # not resolved: payloads and traces stay free of home paths


def _output_dir(output_dir: str) -> Path:
    """Where a session may write: under the working directory, or TESSA_OUTPUT_ROOT."""
    root = os.environ.get("TESSA_OUTPUT_ROOT") or "."
    try:
        return _inside(root, output_dir, "output_dir")
    except ToolError as exc:
        raise ToolError(
            exc.kind,
            exc.message,
            "Leave output_dir out, or name a folder below that one. Only the user can "
            "allow another place, with the TESSA_OUTPUT_ROOT environment variable.",
        )


def _need_labels(s: AgentSession) -> pl.DataFrame:
    if s.labels is None:
        raise ToolError("OrderError", "No labels loaded.", _WINDOWS_HINT)
    return s.labels


_WINDOWS_HINT = (
    "Without labels, give build_events a window length, such as every='1d', to cut the "
    "recordings into windows. For labelled events, call create_session with labels_path."
)


def _need_classes(classes: Iterable[Any]) -> None:
    """Comparing classes takes at least two of them."""
    known = sorted({str(c) for c in classes if c is not None} - {explore.UNLABELLED})
    if len(known) < 2:
        raise ToolError(
            "NoClasses",
            f"There are no classes to compare: the events have {known or 'none'}.",
            "Look at the data itself: view_series, relate_channels, and run_analysis with "
            f"{', '.join(label_free_analyses())}.",
        )


def _windows_caution(s: AgentSession, table: str) -> dict[str, str]:
    """What to mind on a table with several rows per event; empty for one row each."""
    if Rows.of(s.tables[table], s.cfg).independent:
        return {}
    return {
        "caution": "This table has several windows per event. separability allows for that; "
        f"the p-values and intervals of {', '.join(analyses_by_rows('independent'))} do not "
        "and are far too confident. Use a table with one row per event for those."
    }


def _class_name(value: Any) -> str:
    return explore.UNLABELLED if value is None else str(value)


def _need_events(s: AgentSession) -> dict[str, pl.LazyFrame]:
    if not s.events:
        raise ToolError(
            "OrderError",
            "The event dataset has not been built.",
            f"Call build_events('{s.session_id}') first.",
        )
    return s.events


def _load_events(s: AgentSession, labels: pl.DataFrame):
    """The events behind ``labels``, without the channels that must not be used."""
    events = build_events_dict(labels, s.cfg, columns=s.event_columns)
    for key in events:
        events[key] = events[key].drop(list(s.excluded), strict=False)
    return events


def _signals(s: AgentSession, names: list[str] | None, at_most: int | None = None) -> list[str]:
    """Channels or registered features to look at; all raw channels by default."""
    available = s.channels()
    if names is None:
        names = available
        if at_most and len(names) > at_most:
            raise ToolError(
                "InvalidArgument",
                f"There are {len(names)} channels; this takes {at_most} at a time.",
                "Name the ones to look at in `channels`. profile_channels takes them all and "
                "shows which are worth it.",
            )
    names = list(dict.fromkeys(names))
    if ruled_out := [n for n in names if n in s.excluded]:
        raise ToolError(
            "InvalidArgument",
            f"Excluded channel(s): { {n: s.excluded[n] for n in ruled_out} }.",
            "Leave them out.",
        )
    if unknown := [n for n in names if n not in available and n not in s.features]:
        raise ToolError(
            "NotFound",
            f"Unknown channel(s) or feature(s) {unknown}.",
            f"Numeric channels: {available}.",
        )
    if not names or (at_most and len(names) > at_most):
        raise ToolError(
            "InvalidArgument", f"Name 1 to {at_most or 'all'} channels, got {len(names)}."
        )
    return names


def _event_classes(s: AgentSession) -> dict[str, str]:
    """The class of every built event that has one, or "unlabelled" for all if none has."""
    cc = s.cfg.class_col
    events = _need_events(s)
    firsts = pl.collect_all([lf.select(pl.col(cc).first()) for lf in events.values()])
    found = {k: df[cc].cast(pl.String)[0] for k, df in zip(events, firsts, strict=True) if len(df)}
    names = explore.classes_of(pl.Series(list(found.values()), dtype=pl.String))
    return {key: name for key, name in zip(found, names, strict=True) if name is not None}


def _need_table(s: AgentSession, table: str | None) -> str:
    key = table or s.active_table
    if key is None:
        raise ToolError(
            "OrderError",
            "No analysis table has been materialized.",
            f"Call materialize('{s.session_id}') first.",
        )
    if key not in s.tables:
        raise ToolError(
            "NotFound", f"Unknown table {key!r}.", f"Available tables: {sorted(s.tables)}."
        )
    return key


def _load_label_table(path: Path, sheet: str | int, cfg) -> pl.DataFrame:
    """Read labels from Excel, or from parquet/CSV when that is what is on disk."""
    from tessa.labels.base import validate
    from tessa.labels.excel import ExcelLabelSource

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return ExcelLabelSource(path=path, sheet=sheet).load(cfg)
    if suffix == ".parquet":
        return validate(pl.read_parquet(path), cfg)
    if suffix == ".csv":
        return validate(pl.read_csv(path, try_parse_dates=True), cfg)
    raise ToolError(
        "InvalidArgument",
        f"Unsupported label file type {suffix!r}.",
        "Use .xlsx, .parquet or .csv.",
    )


# ── 1. session / data ────────────────────────────────────────────────────────


@tool
def create_session(
    data_root: str,
    labels_path: str | None = None,
    labels_sheet: str | int = 0,
    class_col: str = "class",
    asset_col: str = "asset_id",
    timestamp_col: str = "timestamp",
    output_dir: str = "outputs",
    filename_pattern: str | None = None,
    random_state: int = 42,
    holdout_assets: list[str] | None = None,
    context_path: str | None = None,
) -> dict:
    """Start an analysis session and load the event labels. Call this first.

    Args:
        data_root: Directory holding per-asset parquet files.
        labels_path: Label table (.xlsx, .parquet or .csv) with asset/start/end/class.
        labels_sheet: Worksheet name, or 0-based index, for Excel labels.
        class_col: Column holding the class label.
        asset_col: Column holding the asset id.
        timestamp_col: Timestamp column in the raw parquet files.
        output_dir: Folder for saved runs and reports, below the working directory.
        filename_pattern: Override the raw-file naming regex if it is non-standard.
        random_state: Seed threaded through every estimator.
        holdout_assets: Assets hidden from the whole exploration, so
            confirm_on_holdout has genuinely unseen data at the end.
        context_path: TOML file describing the data, if the user names one.

    Returns:
        The session_id required by every other tool, the classes and assets found, and
        under `background` what the user says about the data.
    """
    root = Path(data_root)
    if not root.exists():
        raise ToolError("NotFound", f"data_root {str(root)!r} does not exist.")
    s = _new_session(
        root,
        output_dir=_output_dir(output_dir),
        class_col=class_col,
        asset_col=asset_col,
        timestamp_col=timestamp_col,
        filename_pattern=filename_pattern,
        random_state=random_state,
        holdout_assets=tuple(holdout_assets or ()),
        background=find_background(context_path),
    )
    out: dict[str, Any] = {"session_id": s.session_id, "data_root": str(root)}

    if labels_path:
        path = Path(labels_path)
        if not path.exists():
            raise ToolError("NotFound", f"labels_path {str(path)!r} does not exist.")
        s.labels = _load_label_table(path, labels_sheet, s.cfg)
        out.update(_label_summary(s))
    else:
        out["note"] = f"No labels loaded. {_WINDOWS_HINT}"
    if told := _background_summary(s, out.get("class_counts")):
        out["background"] = told
    out["next"] = "describe_data, then build_events" + ("" if labels_path else "(every=...)")
    return out


def _background_summary(s: AgentSession, classes: dict[str, int] | None) -> dict[str, Any]:
    known = s.background
    told: dict[str, Any] = {
        "about": known.about,
        "classes": known.classes,
        "excluded_channels": s.excluded,
        "classes_not_in_the_labels": [c for c in known.classes if classes and c not in classes],
    }
    return {k: v for k, v in told.items() if v}


def _label_summary(s: AgentSession) -> dict[str, Any]:
    labels = s.labels
    assert labels is not None
    cc, ac = s.cfg.class_col, s.cfg.asset_col
    summary: dict[str, Any] = {"n_events": labels.height, "columns": labels.columns}
    if cc in labels.columns:
        counts = labels.group_by(cc).len().sort(cc)
        summary["class_counts"] = {
            _class_name(r[cc]): int(r["len"]) for r in counts.iter_rows(named=True)
        }
    if ac in labels.columns:
        summary |= _assets(labels[ac].unique().to_list())
    if s.holdout_assets:
        summary["holdout_assets"] = _few(s.holdout_assets)
    return summary


# A fleet can have thousands of assets, and every answer stays in the context.
MAX_LISTED = 50


def _few(names: Iterable[Any]) -> list[str]:
    """The names, or the first ones and how many more there are."""
    names = [str(n) for n in names]
    if len(names) <= MAX_LISTED:
        return names
    return [*names[:MAX_LISTED], f"and {len(names) - MAX_LISTED} more"]


def _assets(names: Iterable[Any]) -> dict[str, Any]:
    names = sorted(str(n) for n in names)
    return {"n_assets": len(names), "assets": _few(names)}


def _per_asset(counts: dict[str, int]) -> dict[str, float]:
    """Events per asset, or how they spread over a large fleet."""
    if len(counts) <= MAX_LISTED:
        return counts
    n = list(counts.values())
    spread = {"fewest": min(n), "median": float(np.median(n)), "most": max(n)}
    return {"n_assets": len(n), **spread}


def _per_asset_class(labels: pl.DataFrame, cfg: Config) -> list[dict[str, Any]]:
    """Events per asset and class, or per class how many assets have it."""
    ac, cc = cfg.asset_col, cfg.class_col
    per = labels.group_by([ac, cc]).len().sort([ac, cc])
    if per[ac].n_unique() <= MAX_LISTED:
        return [
            {"asset": str(r[ac]), "class": _class_name(r[cc]), "n": int(r["len"])}
            for r in per.iter_rows(named=True)
        ]
    per = per.group_by(cc).agg(pl.len().alias("assets"), pl.col("len").median()).sort(cc)
    return [
        {"class": _class_name(r[cc]), "n_assets": r["assets"], "median_events_per_asset": r["len"]}
        for r in per.iter_rows(named=True)
    ]


@tool
def describe_data(session_id: str, asset_id: str | None = None) -> dict:
    """Describe the raw data: assets, channel names and dtypes, and class balance.

    Call this before inventing features: expressions reference channels by name.

    Args:
        session_id: From create_session.
        asset_id: Inspect this asset's channels; defaults to the first asset.

    Returns:
        Assets, channels with dtypes and what the user says they measure, class counts
        and per-asset event counts.
    """
    from tessa.dataset import Dataset

    s = _session(session_id)
    ds = Dataset(s.cfg)
    out: dict[str, Any] = {"session_id": session_id}
    try:
        assets = ds.assets
    except Exception as exc:
        raise ToolError("NotFound", f"Could not list assets under {s.cfg.data_root}: {exc}")
    out |= _assets(assets)

    target = asset_id or (assets[0] if assets else None)
    if target:
        lf = ds.lazy(target)
        schema = lf.collect_schema()
        out["inspected_asset"] = target
        out["channels"] = [
            {"name": n, "dtype": str(schema[n]), "numeric": bool(schema[n].is_numeric())}
            | s.background.note(n)
            for n in schema.names()
            if n not in s.excluded
        ]
        out["numeric_channels"] = [
            n
            for n in schema.names()
            if schema[n].is_numeric() and n != s.cfg.timestamp_col and n not in s.excluded
        ]
        if s.excluded:
            out["excluded_channels"] = s.excluded
        if recorded := recording(s.cfg, target):
            out["recorded"] = {k: str(v) for k, v in recorded.items()}
            if s.labels is None:
                out["suggested_window"] = suggest_window(recorded)
        # A misspelt name in the context file would otherwise go unnoticed.
        if absent := [n for n in s.background.channels if n not in schema.names()]:
            out["described_but_not_in_this_asset"] = absent
    if s.labels is not None:
        out.update(_label_summary(s))
        ac, cc = s.cfg.asset_col, s.cfg.class_col
        if ac in s.labels.columns and cc in s.labels.columns:
            out["events_per_asset_class"] = _per_asset_class(s.labels, s.cfg)
    return out


@tool
def build_events(
    session_id: str, columns: list[str] | None = None, every: str | None = None
) -> dict:
    """Build the lazy per-event dataset from the labels. Call after create_session.

    Args:
        session_id: From create_session.
        columns: Restrict loading to these raw channels (plus the timestamp).
        every: Without labels: cut the recordings into windows of this length, e.g. "1w".

    Returns:
        Event counts overall and per asset.
    """
    s = _session(session_id)
    note = None
    if every is not None:
        if s.labels is not None and not s.windows:
            raise ToolError(
                "InvalidArgument",
                "This session has labelled events; `every` is for data without labels.",
                "Leave it out. For windows within the events, use materialize(kind='tumbling').",
            )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s.labels, s.windows = regular_windows(s.cfg, every), every
        note = "; ".join(str(w.message) for w in caught) or None
    labels = _need_labels(s)
    if s.holdout_assets:
        ac = s.cfg.asset_col
        labels = labels.filter(~pl.col(ac).is_in(list(s.holdout_assets)))
    if ruled_out := [c for c in columns or () if c in s.excluded]:
        raise ToolError(
            "InvalidArgument",
            f"Excluded channel(s): { {c: s.excluded[c] for c in ruled_out} }.",
            "Leave them out of `columns`.",
        )
    s.event_columns = columns
    s.events = _load_events(s, labels)
    per_asset: dict[str, int] = {}
    for asset, _, _ in s.events.windows.values():
        per_asset[str(asset)] = per_asset.get(str(asset), 0) + 1
    return {
        "session_id": session_id,
        "n_events": len(s.events),
        "events_per_asset": _per_asset(per_asset),
        "holdout_excluded": _few(s.holdout_assets),
        "next": "profile_channels, then create_residuals for the channels that follow load or "
        "weather"
        if s.windows
        else "profile_channels, then seed_builtin_features and materialize",
    } | ({"note": note} if note else {})


# ── 2. the signals themselves ────────────────────────────────────────────────


@tool
def exclude_channels(session_id: str, channels: list[str], reason: str) -> dict:
    """Stop using channels that give the answer away or would not be known in time.

    They are not loaded from here on, and features and tables that use them are
    removed. The table in use is rebuilt without them and characterized again.

    Args:
        session_id: From create_session.
        channels: Raw channels to leave out.
        reason: Why they must not be used. Recorded with a saved run.

    Returns:
        Everything excluded so far, what was removed, and the first-pass digest of the
        rebuilt table.
    """
    s = _session(session_id)
    _need_events(s)
    if not reason or not reason.strip():
        raise ToolError("InvalidArgument", "A reason is required.")
    left = [c for c in s.channels() if c not in channels]
    if unknown := [c for c in channels if c not in s.channels() and c not in s.excluded]:
        raise ToolError(
            "NotFound", f"Unknown channel(s) {unknown}.", f"Numeric channels: {s.channels()}."
        )
    if not left:
        raise ToolError("InvalidArgument", "That would leave no channel to analyse.")

    s.excluded |= {c: reason.strip() for c in channels if c not in s.excluded}
    if s.event_columns is not None:
        s.event_columns = [c for c in s.event_columns if c not in s.excluded]
    assert s.events is not None
    for key in s.events:
        s.events[key] = s.events[key].drop(list(s.excluded), strict=False)

    features = [n for n, f in s.features.specs().items() if set(f.deps) & set(s.excluded)]
    for name in features:
        s.features.unregister(name)
        if entry := s.ledger_entry(name):
            entry.verdict = "dropped: reads an excluded channel"
    tables = [
        name
        for name, df in s.tables.items()
        if any(c.startswith(tuple(f"{x}__" for x in [*s.excluded, *features])) for c in df.columns)
    ]
    in_use = s.active_table if s.active_table in tables else None
    request = _request_for(s, in_use) if in_use else None
    for name in tables:
        del s.tables[name], s.recipes[name]
        s.invalidate_runs(name)
    if in_use:
        s.active_table = next(reversed(s.tables), None)

    out: dict[str, Any] = {
        "session_id": session_id,
        "excluded_channels": s.excluded,
        "channels_left": left,
        "n_features_removed": len(features),
        "tables_removed": [name for name in tables if name != in_use],
    }
    if request is None:
        return out
    rebuilt = materialize(session_id, table_name=in_use, **request)
    if "error" in rebuilt:
        return out | {"rebuilt": rebuilt}
    out["rebuilt"] = {k: rebuilt[k] for k in ("table", "shape")}
    digest = characterize_classes(session_id, table=in_use)
    if "error" in digest:  # without classes to compare there is nothing to redo
        return out
    return out | {k: v for k, v in digest.items() if k not in out}


def _request_for(s: AgentSession, table: str) -> dict[str, Any]:
    """Arguments for materialize that build ``table`` again from what is left."""
    recipe = s.recipes[table]
    known = recipe["feature_registry"]
    features = known.names() if recipe["feature_names"] is None else recipe["feature_names"]
    sources = recipe["sources"]
    if sources is not None:  # channels and features together, see materialize
        sources = [c for c in sources if c not in known and c not in s.excluded] or None
    spec = recipe["spec"]
    return {
        "kind": spec.kind,
        "every": spec.every,
        "period": spec.period,
        "sources": sources,
        "aggregators": recipe["aggregators"],
        "feature_names": [f for f in features if f in s.features],
    }


@tool
def profile_channels(session_id: str, channels: list[str] | None = None) -> dict:
    """See how each channel behaves: range, gaps, smoothness, and differences by class.

    Start here. It also tells how often the data is sampled, which is what window sizes
    in an expression count, and points out channels that look like a hidden label.

    Args:
        session_id: From create_session.
        channels: Raw channels, or features you created. Defaults to all channels.

    Returns:
        One row per channel, best separating first. `smoothness` is the correlation of
        a sample with the one before (1 is a smooth curve, 0 is noise); `best_auc` runs
        from 0.5 (no difference between classes) to 1. Where `differs` is false, the
        differences in the row are no more than chance gives: do not explain them.
    """
    s = _session(session_id)
    events = _need_events(s)
    asked = channels is not None
    names = _signals(s, channels)
    rows = explore.profile(events, s.cfg, names, s.features)
    for row in rows:
        if row["distinct_values_per_event"] <= FEW_VALUES and row["best_auc"] >= SEPARATES:
            row["warning"] = (
                "Takes only a few values, yet separates the classes: it may have been "
                "filled in afterwards, or encode the label. If it would not be known when "
                "the answer is needed, use exclude_channels."
            )
    sampling = explore.sampling(events, s.cfg.timestamp_col, _event_classes(s))
    if sampling["length_auc"] >= HELPS:
        sampling["warning"] = (
            "Events of one class are longer. Minima, maxima, counts and sums change with "
            "the length alone, so check that a feature built on them is not just that."
        )
    out: dict[str, Any] = {
        "session_id": session_id,
        "sampling": _short(sampling),
        "n_channels": len(rows),
        "rows": _short(rows if asked else rows[:MAX_PROFILED]),
    }
    if len(out["rows"]) < len(rows):
        out["not_shown"] = [r["channel"] for r in rows[MAX_PROFILED:]]
    return _fit(out, "Ask for fewer channels at a time.")


@tool
def view_series(
    session_id: str,
    channels: list[str],
    event_ids: list[str] | None = None,
    points: int = 20,
    start: float = 0.0,
    end: float = 1.0,
    center: bool = False,
) -> dict:
    """Look at signals over time: the typical course per class, or single events.

    Shows WHEN classes differ (a drift, a spike, only at the end), which a table with
    one row per event cannot.

    Args:
        session_id: From create_session.
        channels: Raw channels, or features you created.
        event_ids: Show these events one by one instead of the typical course per class.
        points: Number of equal time steps.
        start: Fraction of the event to start at; with `end`, enlarges a part.
        end: Fraction of the event to end at.
        center: Subtract each event's own mean, to compare shapes rather than levels.

    Returns:
        Per class: median and quartiles over the events at every step, and some event
        ids. Per event: mean, min and max at every step.
    """
    s = _session(session_id)
    events = _need_events(s)
    names = _signals(s, channels, MAX_COMPARED)
    if not 0 <= start < end <= 1:
        raise ToolError("InvalidArgument", "Use fractions with 0 <= start < end <= 1.")
    if unknown := [e for e in event_ids or () if e not in events]:
        raise ToolError(
            "NotFound",
            f"Unknown event_ids {unknown}.",
            "Call this without event_ids to get some for each class.",
        )
    if len(event_ids or ()) > MAX_SERIES_EVENTS:
        raise ToolError("InvalidArgument", f"Look at {MAX_SERIES_EVENTS} events at most.")
    class_of = _event_classes(s)
    n_lines = 3 * len(names) * (len(event_ids) if event_ids else len(set(class_of.values())))
    if points < 2 or points * n_lines > MAX_SERIES_VALUES:
        raise ToolError(
            "BudgetError",
            f"{points} points for this many series are too many to read.",
            f"Use 2 to {max(2, MAX_SERIES_VALUES // n_lines)} points, or fewer channels.",
        )

    out: dict[str, Any] = {"session_id": session_id, "points": points, "from": start, "to": end}
    if event_ids:
        out["events"] = {}
        for event in event_ids:
            course = explore.event_course(
                events[event], s.cfg, names, s.features, points, start, end
            )
            if center:
                course = {c: explore.centred(lines) for c, lines in course.items()}
            out["events"][event] = {"class": class_of.get(event), "channels": _short(course)}
        return out
    chosen = explore.sample_events(class_of)
    out["channels"] = _short(
        explore.class_course(events, chosen, s.cfg, names, s.features, points, start, end, center)
    )
    out["events_per_class"] = {name: len(ids) for name, ids in chosen.items()}
    out["example_event_ids"] = {name: ids[:3] for name, ids in chosen.items()}
    return out


@tool
def relate_channels(session_id: str, channels: list[str] | None = None, max_lag: int = 20) -> dict:
    """See how channels move together in each class, and which one moves first.

    Use it when no channel separates the classes by itself: the difference may be in how
    two of them relate.

    Args:
        session_id: From create_session.
        channels: 2 to 8 raw channels, or features you created. Defaults to all channels.
        max_lag: How many samples apart to look for the strongest correlation.

    Returns:
        One row per pair that is related, those that differ between classes first, and the
        names of the pairs that are not related. `peak_lag` is how many samples channel_b
        trails channel_a; negative means channel_b moves first. Where `differs` is false,
        the classes are alike as far as these events show. To use a lag of 5 in an
        expression, write pl.col("a") * pl.col("b").shift(-5).
    """
    s = _session(session_id)
    events = _need_events(s)
    names = _signals(s, channels, MAX_COMPARED)
    if len(names) < 2 or not 0 <= max_lag <= 500:
        raise ToolError("InvalidArgument", "Give at least 2 channels, and a max_lag of 0 to 500.")
    chosen = explore.sample_events(_event_classes(s))
    rows, unrelated = explore.relations(events, chosen, s.cfg, names, s.features, max_lag)
    out = {"session_id": session_id, "rows": _short(rows), "not_related": unrelated}
    return _fit(out, "Ask for fewer channels.")


@tool
def search_features(
    session_id: str,
    channels: list[str] | None = None,
    lags: list[int] | None = None,
    classes: list[str] | None = None,
    top_n: int = 8,
) -> dict:
    """Try every ratio and lagged product of two channels, and return what holds up.

    Brute force for relations between two channels. It knows nothing of what they
    measure and cannot combine three, so an empty result does not mean that the classes
    look alike. A feature you created can stand in for a channel.

    Args:
        session_id: From create_session.
        channels: 2 to 8 raw channels, or features you created. Defaults to all channels.
        lags: Shifts in samples to try for the products. Defaults to 0, 2, 5, 10 and 20.
        classes: Two classes to tell apart. Defaults to every pair, averaged.
        top_n: How many of the best to check, at most 20.

    Returns:
        Expressions for try_features, best first. They were picked on half of the assets
        (`auc`) and checked on the other half (`check_auc`). Those that failed the check
        are only counted: they looked good by luck.
    """
    s = _session(session_id)
    events = _need_events(s)
    names = _signals(s, channels, MAX_COMPARED)
    lags = sorted({abs(int(x)) for x in (explore.SEARCH_LAGS if lags is None else lags)})
    if len(names) < 2 or len(lags) > 8:
        raise ToolError("InvalidArgument", "Give at least 2 channels and at most 8 lags.")
    _need_classes(_event_classes(s).values())
    operands = {}
    for name in names:
        entry = s.ledger_entry(name)
        if name not in s.features:
            operands[name] = f'pl.col("{name}")'
        elif entry is not None and entry.kind == "feature":
            # Spelled out, so that the result is an expression over raw channels.
            operands[name] = f"({entry.expression})"
        else:
            raise ToolError(
                "InvalidArgument",
                f"{name!r} is a stock feature or a residual.",
                "Pass raw channels, or features you made yourself.",
            )

    candidates = explore.pair_expressions(operands, lags)
    registry = FeatureRegistry()
    for name, expression in candidates.items():
        compiled = compile_feature_expression(expression)
        registry.register(FeatureSpec(name=name, deps=compiled.deps, factory=compiled.factory))
    table = materialize_frames(
        events,
        WindowSpec.event(),
        s.cfg,
        sources=list(candidates),
        aggregators=SEARCH_AGGREGATORS,
        feature_names=list(candidates),
        feature_registry=registry,
        aggregator_registry=s.aggregators,
    )
    known = sorted(table[s.cfg.class_col].cast(pl.String).drop_nulls().unique())
    pairs = list(combinations(known, 2))
    if classes:
        if len(set(classes)) != 2 or not set(classes) <= set(known):
            raise ToolError("InvalidArgument", "Name two classes.", f"Classes: {known}.")
        pairs = [(classes[0], classes[1])]
    ranked = explore.rank_candidates(
        table,
        [f"{name}__{a}" for name in candidates for a in SEARCH_AGGREGATORS],
        s.cfg.class_col,
        pairs,
    )
    s.n_searched += len(candidates)

    best: dict[str, dict[str, Any]] = {}
    for row in ranked:  # the best aggregator of each expression
        name, _, aggregator = row.pop("column").rpartition("__")
        best.setdefault(
            name, {"expression": candidates[name], "best_aggregator": aggregator, **row}
        )
    checked = list(best.values())[: max(1, min(top_n, 20))]
    rows = [row for row in checked if row.pop("holds") is not False]
    out: dict[str, Any] = {
        "session_id": session_id,
        "n_tried": len(candidates),
        "n_failed_the_check": len(checked) - len(rows),
        "rows": _short(rows),
    }
    if not rows:
        out["next"] = (
            "No relation of two channels holds up on the other assets. If the classes "
            "differ, it is in something else: ask what the channels measure and what "
            "several of them mean together, and test that with try_features."
        )
    elif rows[0]["check_auc"] is None:
        out["next"] = "Too few assets to check these: treat them as guesses."
    else:
        out["next"] = "try_features with the ones that have a plausible reason to work."
    return out


def _short(value: Any) -> Any:
    """JSON-ready with 4 significant digits: these payloads are mostly numbers."""
    if isinstance(value, dict):
        return {str(k): _short(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_short(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.4g}") if np.isfinite(value) else None
    return render.jsonable(value)


def _fit(payload: dict[str, Any], advice: str) -> dict[str, Any]:
    payload, trimmed = render.fit_bytes(payload)
    if trimmed:
        payload["note"] = f"Trimmed to fit. {advice}"
    return payload


# ── 3. features ──────────────────────────────────────────────────────────────


@tool
def list_capabilities(session_id: str) -> dict:
    """List what you can currently use: features, aggregators, analyses, and the DSL.

    Args:
        session_id: From create_session.

    Returns:
        Session features and aggregators, the analysis catalogue in compact form,
        and the allowlist of Polars functions and methods usable in expressions.
    """
    s = _session(session_id)
    return {
        "session_id": session_id,
        "features": s.features.names(),
        "aggregators": s.aggregators.names(),
        "analyses": analysis_names(),
        "analysis_catalogue": compact_catalogue(),
        "expression_language": allowlist_reference(),
        "tables": sorted(s.tables),
        "active_table": s.active_table,
    }


@tool
def describe_analysis(name: str) -> dict:
    """Full parameter list and result frames for one analysis.

    Args:
        name: Analysis name, e.g. "separability".

    Returns:
        Parameters with types and defaults, the result frames it produces, and any caveat.
    """
    return analysis_entry(name)


@tool
def seed_builtin_features(
    session_id: str,
    sources: list[str] | None = None,
    kinds: list[str] | None = None,
    windows: list[int] | None = None,
) -> dict:
    """Register stock features (rolling mean/std, first difference, z-score) per channel.

    A cheap strong baseline, so you only hand-write expressions where the stock
    set is not enough.

    Args:
        session_id: From create_session.
        sources: Channels to build features for. Defaults to the numeric channels.
        kinds: Any of roll_mean, roll_std, diff1, zscore, const_count. Defaults to
            roll_mean, roll_std, diff1.
        windows: Window sizes for the windowed kinds. Defaults to [10, 50].

    Returns:
        The feature names registered, and any that were skipped as duplicates.
    """
    s = _session(session_id)
    _need_events(s)
    kinds = kinds or ["roll_mean", "roll_std", "diff1"]
    windows = windows or [10, 50]
    unknown = [k for k in kinds if k not in _BUILTIN_KINDS]
    if unknown:
        raise ToolError(
            "InvalidArgument",
            f"Unknown feature kinds {unknown}.",
            f"Valid kinds: {sorted(_BUILTIN_KINDS)}.",
        )

    if sources is None:
        sources = s.channels()

    added, skipped = [], []
    for source in sources:
        for kind in kinds:
            fn = _BUILTIN_KINDS[kind]
            targets = windows if kind in _WINDOWED_KINDS else [None]
            for w in targets:
                try:
                    if w is None:
                        fn(source, registry=s.features)
                    else:
                        fn(source, w, registry=s.features)
                except ValueError:
                    skipped.append(f"{source}:{kind}{'' if w is None else f':{w}'}")
                    continue
                name = s.features.names()[-1]
                added.append(name)
                s.ledger.append(
                    FeatureLedgerEntry(
                        name=name,
                        kind="builtin",
                        expression=f"{kind}({source}" + (f", {w})" if w else ")"),
                        rationale="stock baseline feature",
                        deps=(source,),
                    )
                )
    return {
        "session_id": session_id,
        "registered": added,
        "skipped_duplicates": skipped,
        "n_features_total": len(s.features.names()),
    }


def _preview(s: AgentSession, factory, name: str, event_id: str | None, n_rows: int) -> dict:
    events = _need_events(s)
    key = event_id or next(iter(events))
    if key not in events:
        raise ToolError(
            "NotFound",
            f"Unknown event_id {key!r}.",
            f"There are {len(events)} events; omit event_id to use the first.",
        )
    lf = events[key].head(min(n_rows, MAX_PREVIEW_ROWS))
    try:
        col = lf.select(factory().alias(name)).collect()[name]
    except Exception as exc:
        raise ToolError(
            "PolarsError",
            f"Expression failed on real data: {type(exc).__name__}: {exc}",
            "Check the channel names with describe_data.",
        )
    n = col.len()
    stats: dict[str, Any] = {
        "dtype": str(col.dtype),
        "n_rows": int(n),
        "null_fraction": round(float(col.null_count()) / n, 4) if n else 1.0,
        "event_id": key,
    }
    if col.dtype.is_numeric() and n:
        clean = col.drop_nulls().drop_nans() if col.dtype.is_float() else col.drop_nulls()
        if clean.len():
            stats.update(
                n_unique=int(clean.n_unique()),
                min=render.jsonable(clean.min()),
                mean=render.jsonable(clean.mean()),
                max=render.jsonable(clean.max()),
                std=render.jsonable(clean.std()),
            )
    stats["head"] = [render.jsonable(v) for v in col.head(10).to_list()]
    return stats


@tool
def preview_feature(
    session_id: str,
    expression: str,
    name: str = "__preview__",
    event_id: str | None = None,
    n_rows: int = 2000,
) -> dict:
    """Compile an expression and try it on one event, WITHOUT registering it.

    Use this to iterate cheaply. Reject a candidate whose null_fraction is high
    or whose n_unique is tiny — it will not discriminate anything.

    Args:
        session_id: From create_session.
        expression: A Polars expression, e.g. 'pl.col("temperature").rolling_std(50)'.
        name: Name to give the previewed column.
        event_id: Which event to try it on; defaults to the first.
        n_rows: How many rows of that event to use.

    Returns:
        dtype, null fraction, n_unique, summary statistics and the first values.
    """
    s = _session(session_id)
    compiled = compile_feature_expression(expression)
    s.n_previewed += 1
    stats = _preview(s, compiled.factory, name, event_id, n_rows)
    return {
        "session_id": session_id,
        "ok": True,
        "expression": expression,
        "deps": list(compiled.deps),
        **stats,
    }


@tool
def create_feature(
    session_id: str,
    name: str,
    expression: str,
    rationale: str,
    replace: bool = False,
) -> dict:
    """Register a new per-sample feature from a Polars expression.

    The expression is validated and tried on one event before anything is
    registered, so a broken expression never enters the registry.

    Args:
        session_id: From create_session.
        name: Output column name, e.g. "temperature__volatility".
        expression: A Polars expression, e.g. 'pl.col("temperature").rolling_std(50)'.
        rationale: Why this feature should separate the classes. Recorded in the ledger.
        replace: Overwrite an existing feature of the same name.

    Returns:
        The registered name, derived dependencies and the preview statistics.
    """
    s = _session(session_id)
    _need_events(s)
    if not rationale or not rationale.strip():
        raise ToolError(
            "InvalidArgument",
            "A rationale is required.",
            "Say what you expect this feature to capture.",
        )
    # Under the name of an existing column it would replace that column in every table.
    ids = {"event_id", s.cfg.asset_col, s.cfg.class_col, s.cfg.timestamp_col}
    if name in ids | set(s.channels()) | set(getattr(s.events, "label_cols", ())):
        raise ToolError(
            "InvalidArgument",
            f"{name!r} is a reserved column name.",
            "It is a channel or a label column of the data; pick another name.",
        )
    if name in s.features:
        if not replace:
            raise ToolError(
                "DuplicateName",
                f"Feature {name!r} already exists.",
                "Pass replace=true, or pick another name.",
                existing=s.features.get(name).deps,
            )
        s.features.unregister(name)

    compiled = compile_feature_expression(expression)
    stats = _preview(s, compiled.factory, name, None, 2000)
    s.features.register(FeatureSpec(name=name, deps=compiled.deps, factory=compiled.factory))

    s.ledger = [e for e in s.ledger if e.name != name]
    s.ledger.append(
        FeatureLedgerEntry(
            name=name,
            kind="feature",
            expression=expression,
            rationale=rationale.strip(),
            deps=compiled.deps,
            preview=stats,
        )
    )
    return {
        "session_id": session_id,
        "registered": name,
        "deps": list(compiled.deps),
        "preview": stats,
        "n_features_total": len(s.features.names()),
        "next": "materialize to include it in an analysis table",
    }


@tool
def try_features(
    session_id: str,
    features: list[dict],
    baseline_table: str | None = None,
    table_name: str | None = None,
) -> dict:
    """Test ideas in one call: create the features, build a table with them, score it.

    The quickest way from an idea to evidence. The new table holds the baseline, the
    features you made earlier and have not dropped, and these.

    Args:
        session_id: From create_session.
        features: One object per feature, with the keys `name`, `expression` (Polars, as
            for create_feature) and `rationale` (why it should separate the classes).
        baseline_table: The table to extend and compare with. Defaults to "baseline".
        table_name: Name for the new table. Defaults to the next free "augmented_<n>".

    Returns:
        The new table's name, its separability against the baseline's, the best AUC and
        rank of every feature, and what was wrong with those that could not be created.
    """
    s = _session(session_id)
    first = "baseline" if "baseline" in s.tables else next(iter(s.tables), None)
    base = _need_table(s, baseline_table or first)
    _need_classes(s.tables[base][s.cfg.class_col].unique())
    if not features:
        raise ToolError("InvalidArgument", "Give at least one feature.")
    if table_name in s.tables:
        raise ToolError("DuplicateName", f"Table {table_name!r} exists.", "Pick another name.")

    rejected: dict[str, Any] = {}
    previews: dict[str, Any] = {}
    for i, idea in enumerate(features):
        missing = {"name", "expression", "rationale"} - set(idea if isinstance(idea, dict) else ())
        if missing:
            rejected[f"feature {i + 1}"] = f"It lacks {sorted(missing)}."
            continue
        made = create_feature(
            session_id, str(idea["name"]), str(idea["expression"]), str(idea["rationale"])
        )
        if "error" in made:
            rejected[str(idea["name"])] = made["error"]
        else:
            keys = ("null_fraction", "n_unique", "min", "max")
            previews[made["registered"]] = {k: made["preview"].get(k) for k in keys}
    if not previews:
        raise ToolError(
            "InvalidArgument",
            "None of the features could be created.",
            "Correct them and call this again.",
            rejected=rejected,
        )

    request = _request_for(s, base)
    mine = [e.name for e in s.ledger if e.kind in ("feature", "residual") and e.name in s.features]
    request["feature_names"] = list(dict.fromkeys([*request["feature_names"], *mine]))
    if table_name is None:
        n = 1
        while (table_name := f"augmented_{n}") in s.tables:
            n += 1
    built = materialize(session_id, table_name=table_name, **request)
    if "error" in built:
        return built
    out = score_features(session_id, table=table_name, baseline_table=base)
    for row in out.get("scored", []):
        row.update(previews.get(row["feature"], {}))
        row.pop("columns_in_table", None)
    if rejected:
        out["rejected"] = rejected
    out["next"] = (
        f"{table_name!r} is the active table. drop_feature what did not help, then try "
        "better ideas, or report."
    )
    return out


@tool
def create_residuals(
    session_id: str,
    channels: list[str],
    drivers: list[str],
    rationale: str,
    only_when: str | None = None,
    memory: list[int] | None = None,
) -> dict:
    """Keep of each channel what load, speed or weather do not explain.

    Registers "<channel>__residual": the channel minus its fit on the drivers, per asset.

    Args:
        session_id: From create_session.
        channels: Raw channels to explain.
        drivers: Raw channels that set the operating conditions. Never one that the
            fault moves as well: it would explain the fault away.
        rationale: Why these drivers determine these channels.
        only_when: Condition for normal operation, e.g. 'pl.col("power") > 5', if assets
            stand still at times. The residual is empty elsewhere.
        memory: Also use the drivers' mean over these numbers of past samples, as
            temperatures trail the load. Defaults to [6, 36].

    Returns:
        Per channel the share `explained`, on events left out of the fit, and the usual
        size of what remains.
    """
    s = _session(session_id)
    events = _need_events(s)
    if not rationale or not rationale.strip():
        raise ToolError("InvalidArgument", "A rationale is required.")
    raw = s.channels()
    channels, drivers = _signals(s, channels), _signals(s, drivers)
    if made := [c for c in [*channels, *drivers] if c not in raw]:
        raise ToolError("InvalidArgument", f"{made} are features.", "Name raw channels.")
    if both := sorted(set(channels) & set(drivers)):
        raise ToolError("InvalidArgument", f"{both} cannot explain themselves.")
    steps = tuple(sorted({int(m) for m in ([6, 36] if memory is None else memory)}))
    if len(steps) > 4 or any(m < 2 for m in steps):
        raise ToolError("InvalidArgument", "Give at most 4 memory lengths, of 2 samples or more.")
    condition = compile_feature_expression(only_when) if only_when else None

    rows, failed = [], {}
    for channel in channels:
        name = f"{channel}__residual"
        if name in s.features:
            s.features.unregister(name)
        try:
            fit = make_residual(
                events,
                s.cfg,
                channel,
                drivers,
                where=condition.factory() if condition else None,
                memory=steps,
                registry=s.features,
            )
        except ValueError as exc:
            failed[channel] = str(exc)
            continue
        row = {
            "feature": name,
            "explained": fit.explained,
            "typical_error": fit.typical_error,
        }
        rows.append(row)
        when = f", only when {only_when}" if only_when else ""
        s.ledger = [e for e in s.ledger if e.name != name]
        s.ledger.append(
            FeatureLedgerEntry(
                name=name,
                kind="residual",
                expression=f"{channel} minus its fit on {', '.join(drivers)}{when}",
                rationale=rationale.strip(),
                deps=(channel, *drivers),
                preview=_short(row | {"terms": fit.terms, "coefficients": fit.coefficients}),
            )
        )
    if not rows:
        raise ToolError("InvalidArgument", "No channel could be fitted.", failed=failed)
    out: dict[str, Any] = {"session_id": session_id, "registered": _short(rows)}
    if failed:
        out["failed"] = failed
    out["next"] = (
        "Where `explained` is low, other drivers or a condition may be missing. Then materialize "
        "with these features; for deviations, aggregators=['mean'] is enough."
    )
    return out


@tool
def create_aggregator(
    session_id: str, name: str, expression: str, rationale: str, replace: bool = False
) -> dict:
    """Register a new aggregator, which collapses a column to one value per event.

    Refer to the column being aggregated as `c`, e.g.
    'pl.col(c).quantile(0.9) - pl.col(c).quantile(0.1)'.

    Args:
        session_id: From create_session.
        name: Suffix for the output columns, which become "<source>__<name>".
        expression: A Polars expression over `c`.
        rationale: Why this summary statistic should matter. Recorded in the ledger.
        replace: Overwrite an existing aggregator of the same name.

    Returns:
        The registered name and the full aggregator list.
    """
    s = _session(session_id)
    if name in s.aggregators:
        if not replace:
            raise ToolError(
                "DuplicateName",
                f"Aggregator {name!r} already exists.",
                "Pass replace=true, or pick another name.",
            )
        s.aggregators.unregister(name)
    factory = compile_aggregator_expression(expression)
    s.aggregators.register(AggSpec(name=name, factory=factory))
    s.ledger.append(
        FeatureLedgerEntry(
            name=name,
            kind="aggregator",
            expression=expression,
            rationale=(rationale or "").strip(),
        )
    )
    return {"session_id": session_id, "registered": name, "aggregators": s.aggregators.names()}


@tool
def drop_feature(session_id: str, name: str, kind: str = "feature") -> dict:
    """Remove a feature or aggregator that did not earn its place.

    Args:
        session_id: From create_session.
        name: The registered name to remove.
        kind: Either "feature" or "aggregator".

    Returns:
        What remains registered.
    """
    s = _session(session_id)
    registry = s.features if kind == "feature" else s.aggregators
    if kind not in {"feature", "aggregator"}:
        raise ToolError("InvalidArgument", f"kind must be 'feature' or 'aggregator', got {kind!r}.")
    if name not in registry:
        raise ToolError(
            "NotFound", f"No {kind} named {name!r}.", f"Registered: {registry.names()}."
        )
    registry.unregister(name)
    entry = s.ledger_entry(name)
    if entry is not None:
        entry.verdict = "dropped"
    return {"session_id": session_id, "dropped": name, "remaining": registry.names()}


# ── 4. materialization ───────────────────────────────────────────────────────


@tool
def materialize(
    session_id: str,
    kind: str = "event",
    sources: list[str] | None = None,
    aggregators: list[str] | None = None,
    feature_names: list[str] | str | None = None,
    every: str | None = None,
    period: str | None = None,
    table_name: str = "baseline",
    max_columns: int = MAX_COLUMNS,
) -> dict:
    """Build the analysis table: one row per event (or per window).

    By default NO derived features are included: they multiply by aggregators. Pass
    feature_names, or the string "__all__" for every registered feature.

    Args:
        session_id: From create_session.
        kind: "event" (one row per event), "tumbling" or "sliding".
        sources: Raw channels to aggregate, besides the features in feature_names.
            Defaults to all numeric columns.
        aggregators: e.g. ["mean", "std", "min", "max"]. Defaults to those four.
        feature_names: Derived features to include, or "__all__" for all of them.
        every: Window stride for tumbling/sliding windows, e.g. "1h".
        period: Window length for sliding windows, e.g. "6h".
        table_name: Name to store this table under, e.g. "baseline" or "augmented_1".
        max_columns: Refuse to build a table wider than this.

    Returns:
        Table shape, column count and class counts.
    """
    s = _session(session_id)
    events = _need_events(s)

    if feature_names in ("__all__", ["__all__"]):
        resolved_features: list[str] | None = None
        feature_count = len(s.features.names())
    elif feature_names is None:
        resolved_features = []
        feature_count = 0
    else:
        unknown = [f for f in feature_names if f not in s.features]
        if unknown:
            raise ToolError(
                "NotFound",
                f"Unknown feature(s) {unknown}.",
                f"Registered features: {s.features.names()}.",
            )
        resolved_features = list(feature_names)
        feature_count = len(resolved_features)

    if sources:
        # Here `sources` means raw channels, but the materializers read it as every
        # column to aggregate: left out of it, a requested feature is dropped silently.
        wanted = s.features.names() if resolved_features is None else resolved_features
        sources = [c for c in sources if c not in wanted]
        to_aggregate: list[str] | None = [*sources, *wanted]
    else:
        sources = to_aggregate = None

    aggs = aggregators or ["mean", "std", "min", "max"]
    unknown_aggs = [a for a in aggs if a not in s.aggregators]
    if unknown_aggs:
        raise ToolError(
            "NotFound",
            f"Unknown aggregator(s) {unknown_aggs}.",
            f"Registered aggregators: {s.aggregators.names()}.",
        )

    n_sources = len(s.channels() if sources is None else sources)
    projected = (n_sources + feature_count) * len(aggs)
    if projected > max_columns:
        raise ToolError(
            "BudgetError",
            f"That would build about {projected} feature columns "
            f"(({n_sources} sources + {feature_count} features) x {len(aggs)} aggregators), "
            f"over the limit of {max_columns}.",
            "Narrow `sources`, `feature_names`, or `aggregators` — or raise max_columns "
            "deliberately.",
            projected_columns=projected,
        )

    if kind == "event":
        spec = WindowSpec.event()
    elif kind == "tumbling":
        if not every:
            raise ToolError("InvalidArgument", "kind='tumbling' requires `every`, e.g. '1h'.")
        spec = WindowSpec.tumbling(every)
    elif kind == "sliding":
        if not (every and period):
            raise ToolError("InvalidArgument", "kind='sliding' requires `every` and `period`.")
        spec = WindowSpec.sliding(every, period)
    else:
        raise ToolError(
            "InvalidArgument", f"Unknown kind {kind!r}.", "Use 'event', 'tumbling' or 'sliding'."
        )

    recipe: dict[str, Any] = dict(
        spec=spec,
        sources=to_aggregate,
        aggregators=aggs,
        feature_names=resolved_features,
        feature_registry=s.features.copy(),
        aggregator_registry=s.aggregators.copy(),
    )
    df = materialize_frames(events, cfg=s.cfg, **recipe)
    s.tables[table_name] = df
    s.recipes[table_name] = recipe
    s.active_table = table_name
    s.invalidate_runs(table_name)
    for entry in s.ledger:
        if entry.name in (
            resolved_features or (s.features.names() if resolved_features is None else [])
        ):
            if table_name not in entry.tables:
                entry.tables.append(table_name)

    not_features = {s.cfg.timestamp_col, *getattr(events, "label_cols", ())}
    out: dict[str, Any] = {
        "session_id": session_id,
        "table": table_name,
        "shape": list(df.shape),
        "n_feature_columns": sum(1 for c in df.columns if c not in not_features),
        "columns_sample": df.columns[:40],
        "n_columns": len(df.columns),
    }
    if s.cfg.class_col in df.columns:
        counts = df.group_by(s.cfg.class_col).len().sort(s.cfg.class_col)
        out["class_counts"] = {
            _class_name(r[s.cfg.class_col]): int(r["len"]) for r in counts.iter_rows(named=True)
        }
    return out


@tool
def set_active_table(session_id: str, table_name: str) -> dict:
    """Choose which materialized table subsequent analyses run on.

    Args:
        session_id: From create_session.
        table_name: A table created by materialize.

    Returns:
        The active table and its shape.
    """
    s = _session(session_id)
    key = _need_table(s, table_name)
    s.active_table = key
    return {"session_id": session_id, "active_table": key, "shape": list(s.tables[key].shape)}


# ── 5. analysis ──────────────────────────────────────────────────────────────


@tool
def run_analysis(
    session_id: str,
    name: str,
    params: dict | None = None,
    table: str | None = None,
    include_frames: bool = False,
    max_rows: int = 15,
    null_policy: str | None = None,
) -> dict:
    """Run one analysis on a materialized table.

    Returns a headline only: scalars and the shape of each result frame. Use
    get_result for the rows.

    Args:
        session_id: From create_session.
        name: Analysis name; see list_capabilities.
        params: Constructor parameters; see describe_analysis.
        table: Which materialized table to use. Defaults to the active one.
        include_frames: Also inline the (truncated) result frames.
        max_rows: Row cap when include_frames is true.
        null_policy: For missing values: auto (default), keep, drop_rows, drop_features,
            largest_block or impute_median.

    Returns:
        Scalars, available frames and arrays.
    """
    s = _session(session_id)
    key = _need_table(s, table)
    kwargs = coerce_params(name, params)
    if null_policy is not None:
        kwargs["null_policy"] = NullPolicy.of(null_policy)
    if name in analyses_by_rows("over_time") and not Rows.of(s.tables[key], s.cfg).over_time:
        raise ToolError(
            "InvalidArgument",
            f"{name} follows channels over time, but {key!r} has one row per event.",
            "Call materialize with kind='tumbling', an `every` such as '1h' and another "
            "table_name, then run this on that table. Events cut by build_events(every=...) "
            "follow each other already.",
        )
    run = s.run_for(key)
    replaced = bool(kwargs) and name in run.ctx.results
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            warnings.simplefilter("always", UserWarning)
            result = run.run(name, **kwargs)
    except RuntimeError as exc:
        raise ToolError(
            "AnalysisSkipped",
            str(exc),
            "This analysis needs labels the table does not carry; "
            "check class_col and the analysis's needs_labels.",
        )
    except TypeError as exc:
        raise ToolError(
            "InvalidArgument",
            f"{name}: {exc}",
            f"Call describe_analysis('{name}') for the parameter list.",
        )
    payload = render.result_payload(result, max_rows=max_rows, frames=include_frames)
    payload.update(session_id=session_id, table=key)
    if name in analyses_by_rows("independent"):
        payload.update(_windows_caution(s, key))
    if said := _own_warnings(caught):
        payload["warnings"] = said
    if replaced:
        payload["replaced_previous"] = True
        payload["note"] = (
            "Passing params re-runs the analysis and overwrites the cached result, "
            "which is what a later save_run will persist."
        )
    return payload


@tool
def get_result(
    session_id: str,
    name: str,
    frame: str | None = None,
    columns: list[str] | None = None,
    sort_by: str | None = None,
    ascending: bool = False,
    top_n: int = 30,
    offset: int = 0,
    table: str | None = None,
) -> dict:
    """Page into a frame of an already-computed analysis. Does not recompute.

    Args:
        session_id: From create_session.
        name: The analysis whose result you want.
        frame: Which frame, e.g. "table", "summary", "pairs_long". Omit to list them.
        columns: Restrict to these columns.
        sort_by: Sort by this column before slicing.
        ascending: Sort direction.
        top_n: How many rows to return.
        offset: Skip this many rows first, for paging.
        table: Which table's run to read. Defaults to the active one.

    Returns:
        A bounded slice of the requested frame.
    """
    s = _session(session_id)
    key = _need_table(s, table)
    run = s.run_for(key)
    if name not in run.ctx.results:
        raise ToolError(
            "OrderError",
            f"Analysis {name!r} has not been run on table {key!r}.",
            f"Call run_analysis('{session_id}', '{name}') first.",
        )
    from tessa.results import AnalysisResult

    result = AnalysisResult.from_raw(name, run.ctx.results[name])
    if frame is None:
        return {
            "session_id": session_id,
            "analysis": name,
            "frames_available": sorted(result.frames),
            "arrays_available": sorted(result.arrays),
            "hint": "Re-call with frame=<one of frames_available>.",
        }
    if frame not in result.frames:
        raise ToolError(
            "NotFound",
            f"{name!r} has no frame {frame!r}.",
            f"Available frames: {sorted(result.frames)}.",
        )
    payload = render.frame_payload(
        result.frames[frame],
        max_rows=top_n,
        columns=columns,
        sort_by=sort_by,
        ascending=ascending,
        offset=offset,
    )
    payload.update(session_id=session_id, analysis=name, frame=frame, table=key)
    return payload


@tool
def characterize_classes(session_id: str, table: str | None = None) -> dict:
    """Run the standard first-pass battery and return one digest.

    Runs distributions, importance, pairwise and separability together. Use this
    to find where the classes are weakly separated, then target that weakness
    with new features.

    Args:
        session_id: From create_session.
        table: Which table to characterize. Defaults to the active one.

    Returns:
        The separability verdict, top features, and the weakest class pair.
    """
    s = _session(session_id)
    key = _need_table(s, table)
    _need_classes(s.tables[key][s.cfg.class_col].unique())
    run = s.run_for(key)
    digest: dict[str, Any] = {"session_id": session_id, "table": key} | _windows_caution(s, key)
    skipped = _run_all(run, ("distributions", "importance", "pairwise", "separability"))
    if skipped:
        digest["skipped"] = skipped

    digest["separability"] = _separability_summary(run)

    if "importance" in run.ctx.results:
        tbl = run.ctx.results["importance"].get("table")
        if tbl is not None:
            top = tbl.sort_values("rank").head(10) if "rank" in tbl else tbl.head(10)
            keep = [c for c in ("rank", "score_composite", "mean_rank") if c in top.columns]
            digest["top_features"] = render.frame_payload(
                top.reset_index().rename(columns={"index": "feature"})
                if top.index.name or "feature" not in top.columns
                else top,
                max_rows=10,
                columns=["feature", *keep] if keep else None,
            )["rows"]

    weakest = digest["weakest_pair"] = _weakest_pair(run)
    if (weakest.get("best_feature_auc") or 0) >= SEPARATES:
        digest["next"] = (
            "Every pair is already separated by a single feature, so new ones have little "
            "to add. Look at the top features with get_result, then report."
        )
    else:
        digest["next"] = (
            "Target the weakest pair: think of features that would tell it apart, and "
            "test them with try_features."
        )
    return digest


def _own_warnings(caught: list[warnings.WarningMessage], most: int = 4) -> list[str]:
    """What tessa warned about, without the remarks of the libraries below it.

    A server has no one to read its stderr. Missing values are left out, since the
    result has them.
    """
    said = [str(w.message) for w in caught if Path(w.filename).is_relative_to(_TESSA)]
    said = [textwrap.shorten(m, 400) for m in said if not m.startswith("prepare_xy")]
    return list(dict.fromkeys(said))[:most]


def _run_all(run, names: tuple[str, ...]) -> list[str]:
    """Run each analysis, returning what failed and why: one must not cost the others."""
    failed = []
    for name in names:
        try:
            run.run(name)
        except Exception as exc:
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
    return failed


def _separability_summary(run) -> dict[str, Any]:
    raw = run.ctx.results.get("separability")
    if not raw or "summary" not in raw:
        return {}
    row = raw["summary"].iloc[0].to_dict()
    row["missing_values"] = raw.get("missing_values", "none")
    return {k: render.jsonable(v) for k, v in row.items()}


def _weakest_pair(run) -> dict[str, Any]:
    """The class pair whose best feature separates it least — where to aim next."""
    raw = run.ctx.results.get("pairwise")
    if not raw:
        return {}
    long = raw.get("pairs_long")
    if long is None or len(long) == 0 or "auc" not in long.columns:
        return {}
    best = long.groupby(["class_a", "class_b"])["auc"].max().reset_index()
    if best.empty:
        return {}
    worst = best.loc[best["auc"].idxmin()]
    if worst["auc"] >= SEPARATES:
        interpretation = "Even the hardest pair is separated by a single feature."
    elif worst["auc"] >= HELPS:
        interpretation = (
            "Some features separate this pair in part; a new feature aimed at it could add to them."
        )
    else:
        interpretation = (
            "No single feature separates this pair well; it is the most promising "
            "target for a new feature."
        )
    return {
        "class_a": str(worst["class_a"]),
        "class_b": str(worst["class_b"]),
        "best_feature_auc": render.jsonable(worst["auc"]),
        "interpretation": interpretation,
    }


# ── 6. scoring the invented features ─────────────────────────────────────────


@tool
def score_features(
    session_id: str,
    table: str | None = None,
    baseline_table: str | None = None,
    feature_names: list[str] | None = None,
) -> dict:
    """Measure whether the features you invented actually helped.

    Compares separability on `table` against `baseline_table`, and reports each
    feature's importance rank and best pairwise AUC. Results are written into the
    feature ledger.

    Args:
        session_id: From create_session.
        table: The augmented table. Defaults to the active one.
        baseline_table: The table to compare against, e.g. "baseline".
        feature_names: Restrict scoring to these features. Defaults to all invented ones.

    Returns:
        The separability delta, per-feature contributions, and a caution about
        selection bias.
    """
    s = _session(session_id)
    key = _need_table(s, table)
    _need_classes(s.tables[key][s.cfg.class_col].unique())
    run = s.run_for(key)
    skipped = _run_all(run, ("separability", "importance", "pairwise"))
    current = _separability_summary(run)
    out: dict[str, Any] = {
        "session_id": session_id,
        "table": key,
        "separability": current,
    }
    if skipped:
        out["skipped"] = skipped

    if baseline_table:
        base_key = _need_table(s, baseline_table)
        base_run = s.run_for(base_key)
        if failed := _run_all(base_run, ("separability",)):
            out["baseline_skipped"] = failed
        base = _separability_summary(base_run)
        out["baseline_table"] = base_key
        out["baseline_separability"] = base
        if base and current:
            delta = float(current.get("cv_balanced_accuracy") or 0) - float(
                base.get("cv_balanced_accuracy") or 0
            )
            out["delta_cv_balanced_accuracy"] = render.jsonable(delta)
            out["verdict_changed"] = base.get("verdict") != current.get("verdict")

    invented = [e.name for e in s.ledger if e.kind != "builtin"]
    wanted = feature_names or invented
    out["scored"] = _per_feature_metrics(s, run, wanted, key)
    out["selection_bias_caution"] = (
        f"This session created {len(invented)} feature(s), previewed {s.n_previewed} and "
        f"tried {s.n_searched} by search_features. Gains measured on "
        "the same data you selected on are optimistic; p-values here are "
        "permutation-based and folds are asset-grouped, but only confirm_on_holdout "
        "tests genuinely unseen assets."
    )
    return out


def _per_feature_metrics(s: AgentSession, run, wanted: list[str], table: str) -> list[dict]:
    imp = run.ctx.results.get("importance", {}).get("table")
    pw = run.ctx.results.get("pairwise", {}).get("pairs_long")
    df = s.tables[table]
    rows = []
    for feat in wanted:
        # A per-sample feature becomes several aggregate columns: <feature>__<agg>.
        cols = [c for c in df.columns if c == feat or c.startswith(f"{feat}__")]
        metrics: dict[str, Any] = {"feature": feat, "columns_in_table": cols}
        if imp is not None and len(cols):
            present = [c for c in cols if c in imp.index]
            if present:
                sub = imp.loc[present]
                if "rank" in sub.columns:
                    metrics["best_importance_rank"] = int(sub["rank"].min())
                if "score_composite" in sub.columns:
                    metrics["max_score_composite"] = render.jsonable(sub["score_composite"].max())
        if pw is not None and len(pw) and "auc" in pw.columns and cols:
            sub = pw[pw["feature"].isin(cols)]
            if len(sub):
                best = sub.loc[sub["auc"].idxmax()]
                metrics["max_pair_auc"] = render.jsonable(best["auc"])
                metrics["best_pair"] = f"{best['class_a']} vs {best['class_b']}"
        entry = s.ledger_entry(feat)
        if entry is not None:
            entry.metrics[table] = {k: v for k, v in metrics.items() if k != "feature"}
        rows.append(metrics)
    return rows


@tool
def feature_ledger(session_id: str) -> dict:
    """The record of every feature invented this session and how it fared.

    Args:
        session_id: From create_session.

    Returns:
        Ledger entries with expression, rationale, measured metrics and verdict.
    """
    s = _session(session_id)
    entries = s.ledger_as_dicts()
    for entry in entries:  # the fits themselves are for the saved run, not for reading
        entry["preview"] = {
            k: v for k, v in entry["preview"].items() if k not in ("terms", "coefficients")
        }
    return {
        "session_id": session_id,
        "n_previewed": s.n_previewed,
        "n_searched": s.n_searched,
        "excluded_channels": s.excluded,
        "entries": entries,
    }


@tool
def confirm_on_holdout(session_id: str, table: str | None = None) -> dict:
    """Re-test on the held-out assets. Use once, at the end.

    Trains on the explored assets with the table's exact features, then scores
    the held-out assets once. Everything before this measured performance on data
    you selected features against; this is the only check on unseen assets.

    Args:
        session_id: From create_session (which must have been given holdout_assets).
        table: Which table's feature set to re-test. Defaults to the active one.

    Returns:
        Balanced accuracy on the held-out assets, with a p-value and a verdict.
    """
    s = _session(session_id)
    if not s.holdout_assets:
        raise ToolError(
            "InvalidArgument",
            "This session reserved no holdout assets.",
            "Pass holdout_assets to create_session to enable this check.",
        )
    key = _need_table(s, table)
    labels = _need_labels(s)
    ac = s.cfg.asset_col
    held = labels.filter(pl.col(ac).is_in(list(s.holdout_assets)))
    if held.is_empty():
        raise ToolError("NotFound", "No labelled events belong to the held-out assets.")

    events = _load_events(s, held)
    df = materialize_frames(events, cfg=s.cfg, **s.recipes[key])
    try:
        result = holdout_test(s.run_for(key).ctx, df)
    except Exception as exc:
        raise ToolError("AnalysisSkipped", f"Could not evaluate the holdout: {exc}")
    return {
        "session_id": session_id,
        "holdout_assets": _few(s.holdout_assets),
        "table": key,
        "n_events": len(events),
        "holdout": {k: render.jsonable(v) for k, v in result.items()},
        "note": "Trained on the explored assets, scored once on assets excluded from "
        "every earlier step. Changing features after seeing this makes it optimistic too.",
    }


# ── 7. persistence ───────────────────────────────────────────────────────────


@tool
def save_run(session_id: str, name: str | None = None, table: str | None = None) -> dict:
    """Save the completed analyses, with the feature ledger in the manifest.

    Args:
        session_id: From create_session.
        name: Run folder name, without path separators. Defaults to a timestamp.
        table: Which table's results to save. Defaults to the active one.

    Returns:
        The path written, and which analyses it contains.
    """
    s = _session(session_id)
    key = _need_table(s, table)
    run = s.run_for(key)
    if not run.ctx.results:
        raise ToolError(
            "OrderError",
            "No analyses have been run on this table.",
            "Call run_analysis or characterize_classes first.",
        )
    runs = Path(s.cfg.output_dir) / "runs"
    if name is not None and _inside(runs, name, "name").resolve().parent != runs.resolve():
        raise ToolError("InvalidArgument", f"name {name!r} contains a path separator.")
    store = ResultStore(runs)
    path = store.save_run(
        run.ctx.results,
        s.cfg,
        df=s.tables[key],
        name=name,
        extra_manifest={
            "target_col": run.ctx.target_col,
            "table": key,
            "session_id": session_id,
            "feature_ledger": s.ledger_as_dicts(),
            "holdout_assets": list(s.holdout_assets),
            "background": dataclasses.asdict(s.background),
            "excluded_channels": s.excluded,
        },
    )
    return {
        "session_id": session_id,
        "path": str(path),
        "analyses": sorted(run.ctx.results),
        "note": "The manifest records the expressions behind every invented column.",
    }


@tool
def write_report(session_id: str, path: str | None = None, table: str | None = None) -> dict:
    """Write a self-contained static HTML report of the analyses run so far.

    Args:
        session_id: From create_session.
        path: File name ending in .html, inside output_dir. Defaults to report.html.
        table: Which table's results to report. Defaults to the active one.

    Returns:
        The path written.
    """
    s = _session(session_id)
    key = _need_table(s, table)
    run = s.run_for(key)
    if not run.ctx.results:
        raise ToolError(
            "OrderError",
            "No analyses have been run on this table.",
            "Call run_analysis or characterize_classes first.",
        )
    out = _inside(s.cfg.output_dir, path or "report.html", "path")
    if out.suffix.lower() != ".html":
        raise ToolError("InvalidArgument", f"path {path!r} does not end in .html.")
    out.parent.mkdir(parents=True, exist_ok=True)
    written = run.report(out)
    return {"session_id": session_id, "path": str(written)}


# ── the surface ──────────────────────────────────────────────────────────────

TOOL_FUNCTIONS: list[Callable[..., dict]] = [
    create_session,
    describe_data,
    build_events,
    profile_channels,
    view_series,
    relate_channels,
    search_features,
    exclude_channels,
    list_capabilities,
    describe_analysis,
    seed_builtin_features,
    preview_feature,
    try_features,
    create_feature,
    create_residuals,
    create_aggregator,
    drop_feature,
    materialize,
    set_active_table,
    run_analysis,
    get_result,
    characterize_classes,
    score_features,
    feature_ledger,
    confirm_on_holdout,
    save_run,
    write_report,
]

TOOLS_BY_NAME: dict[str, Callable[..., dict]] = {fn.__name__: fn for fn in TOOL_FUNCTIONS}


def call_tool(name: str, arguments: dict[str, Any]) -> dict:
    """Dispatch by name, validating the arguments against the signature."""
    fn = TOOLS_BY_NAME.get(name)
    if fn is None:
        rejected = ToolError(
            "UnknownTool", f"No tool named {name!r}.", f"Available tools: {sorted(TOOLS_BY_NAME)}."
        ).payload()
        tracing.record_failure(name, arguments, rejected)
        return rejected
    try:
        inspect.signature(fn).bind(**arguments)
    except TypeError as exc:
        rejected = ToolError(
            "InvalidArgument", f"{name}: {exc}", f"Signature: {name}{inspect.signature(fn)}"
        ).payload()
        tracing.record_failure(name, arguments, rejected)
        return rejected
    return fn(**arguments)
