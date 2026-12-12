"""Looking at the signals themselves: what the exploration tools compute.

An analysis table holds one row per event, so whatever happens *within* an event
is invisible there unless a feature captures it. These functions describe the
samples: how each channel behaves, its course over an event, how two channels move
together, and which simple combination of two tells the classes apart.

No session and no tool plumbing here; :mod:`tessa.ai.tools` adds that.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any, Iterable

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata, t

from tessa.config import Config
from tessa.features.aggregates import AggregatorRegistry, AggSpec
from tessa.features.materialize import to_per_sample
from tessa.features.registry import FeatureRegistry
from tessa.features.windows import WindowSpec, materialize

__all__ = [
    "SEARCH_LAGS",
    "STATISTICS",
    "UNLABELLED",
    "auc",
    "centred",
    "class_course",
    "classes_of",
    "event_course",
    "pair_expressions",
    "profile",
    "rank_candidates",
    "relations",
    "sample_events",
    "sampling",
]

# Enough events to describe a class; more would only cost time.
EVENTS_PER_CLASS = 40
# The one group that events form when none of them has a class.
UNLABELLED = "unlabelled"


def classes_of(column: pl.Series) -> np.ndarray:
    """The class of every row as text, ``None`` where it is not known.

    When no row has one, they all form a single group, so that the signals can be
    looked at without labels. Next to known classes, unlabelled rows are no class.
    """
    names = column.cast(pl.String)
    return (names if names.drop_nulls().len() else names.fill_null(UNLABELLED)).to_numpy()


def auc(a: np.ndarray, b: np.ndarray) -> float | None:
    """Chance that a value of ``b`` exceeds one of ``a``. 0.5 means no difference."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    ranks = rankdata(np.concatenate([a, b]))
    return float((ranks[len(a) :].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """How well one value separates two classes, from 0.5 (not at all) to 1."""
    value = auc(a, b)
    return 0.5 if value is None else max(value, 1 - value)


def _best_pair(by_class: dict[str, np.ndarray]) -> tuple[float, tuple[str, str] | None]:
    """The two classes a value separates best, and how well."""
    pairs = [(_apart(by_class[a], by_class[b]), (a, b)) for a, b in combinations(by_class, 2)]
    return max(pairs, key=lambda p: p[0]) if pairs else (0.5, None)


def _beyond_chance(value: float, n_a: int, n_b: int, tries: int) -> bool:
    """Whether an AUC is more than the best of ``tries`` gives when nothing differs.

    Without this, a reader takes the largest of many small differences for a finding.
    """
    if min(n_a, n_b) < 2:
        return False
    spread = np.sqrt((n_a + n_b + 1) / (12 * n_a * n_b))
    return bool(value >= 0.5 + norm.isf(0.05 / (2 * max(tries, 1))) * spread)


# ── channel by channel ───────────────────────────────────────────────────────


def _smoothness(column: str) -> pl.Expr:
    """Correlation of each sample with the one before: 1 is a smooth curve, 0 is noise."""
    x = pl.col(column).drop_nulls()
    return pl.corr(x, x.shift(1))


STATISTICS = {
    "mean": lambda c: pl.col(c).mean(),
    "std": lambda c: pl.col(c).std(),
    "min": lambda c: pl.col(c).min(),
    "max": lambda c: pl.col(c).max(),
    "missing": lambda c: pl.col(c).is_null().mean(),
    "distinct": lambda c: pl.col(c).drop_nulls().n_unique(),
    "smoothness": _smoothness,
}
_COMPARED = ("mean", "std", "min", "max", "smoothness")


def profile(
    events: dict[str, pl.LazyFrame], cfg: Config, channels: list[str], features: FeatureRegistry
) -> list[dict[str, Any]]:
    """One entry per channel, the ones that separate the classes best first."""
    statistics = AggregatorRegistry()
    for name, factory in STATISTICS.items():
        statistics.register(AggSpec(name, factory))
    table = materialize(
        events,
        WindowSpec.event(),
        cfg,
        sources=channels,
        aggregators=statistics.names(),
        feature_names=[c for c in channels if c in features],
        feature_registry=features,
        aggregator_registry=statistics,
    )
    classes = classes_of(table[cfg.class_col])
    names = sorted({c for c in classes if c is not None})
    tries = len(channels) * len(_COMPARED) * len(list(combinations(names, 2)))

    rows = []
    for channel in channels:
        values = {
            s: table[f"{channel}__{s}"].cast(pl.Float64).to_numpy().astype(float)
            for s in STATISTICS
        }
        apart = {s: _best_pair({c: values[s][classes == c] for c in names}) for s in _COMPARED}
        best = max(apart, key=lambda s: apart[s][0])
        row: dict[str, Any] = {
            "channel": channel,
            "min": _nan(np.nanmin, values["min"]),
            "median_level": _nan(np.nanmedian, values["mean"]),
            "max": _nan(np.nanmax, values["max"]),
            "missing_fraction": float(values["missing"].mean()),
            "distinct_values_per_event": float(np.median(values["distinct"])),
            "by_class": {
                c: {
                    "level": _nan(np.nanmedian, values["mean"][classes == c]),
                    "std": _nan(np.nanmedian, values["std"][classes == c]),
                    "smoothness": _nan(np.nanmedian, values["smoothness"][classes == c]),
                }
                for c in names
            },
            "best_auc": apart[best][0],
            "best_statistic": best,
            "differs": False,
        }
        if pair := apart[best][1]:
            row["differs"] = _beyond_chance(
                apart[best][0], *(np.sum(classes == c) for c in pair), tries
            )
            if len(names) > 2:
                row["best_pair"] = " vs ".join(pair)
        rows.append(row)
    return sorted(rows, key=lambda r: -r["best_auc"])


def _nan(reduce: Any, values: np.ndarray) -> float | None:
    """``reduce`` over the finite values, or ``None`` when there are none."""
    finite = values[np.isfinite(values)]
    return float(reduce(finite)) if len(finite) else None


def sampling(
    events: dict[str, pl.LazyFrame], timestamp: str, class_of: dict[str, str]
) -> dict[str, Any]:
    """How long events are and how often they are sampled: what window sizes mean.

    ``length_auc`` tells whether the classes differ in length already, since minima,
    maxima and sums change with it.
    """
    ts = pl.col(timestamp)
    queries = [
        lf.select(
            rows=pl.len(),
            seconds=(ts.max() - ts.min()).dt.total_seconds(fractional=True),
            step=ts.diff().median().dt.total_seconds(fractional=True),
        )
        for lf in events.values()
    ]
    found = pl.concat(pl.collect_all(queries))
    classes = np.array([class_of.get(event, "") for event in events])
    rows = found["rows"].to_numpy().astype(float)
    by_class = {name: rows[classes == name] for name in sorted(set(class_of.values()))}
    return {
        "rows_per_event_median": found["rows"].median(),
        "rows_per_event_min": found["rows"].min(),
        "rows_per_event_max": found["rows"].max(),
        "event_seconds_median": found["seconds"].median(),
        "seconds_between_samples_median": found["step"].median(),
        "rows_by_class_median": {name: _nan(np.median, r) for name, r in by_class.items()},
        "length_auc": _best_pair(by_class)[0],
    }


# ── over the course of an event ──────────────────────────────────────────────


def sample_events(
    class_of: dict[str, str], per_class: int = EVENTS_PER_CLASS
) -> dict[str, list[str]]:
    """Up to ``per_class`` events of each class, spread over the list and so the assets."""
    by_class: dict[str, list[str]] = defaultdict(list)
    for event, name in class_of.items():
        by_class[name].append(event)
    chosen = {}
    for name in sorted(by_class):
        ids = by_class[name]
        picks = np.linspace(0, len(ids) - 1, min(per_class, len(ids))).round().astype(int)
        chosen[name] = [ids[i] for i in picks]
    return chosen


def _samples(
    lf: pl.LazyFrame, cfg: Config, channels: list[str], features: FeatureRegistry
) -> pl.DataFrame:
    """One event's channels or features as floats, with the timestamp first."""
    frame = to_per_sample(lf, cfg, [c for c in channels if c in features], features)
    return frame.select(cfg.timestamp_col, pl.col(channels).cast(pl.Float64)).collect()


def event_course(
    lf: pl.LazyFrame,
    cfg: Config,
    channels: list[str],
    features: FeatureRegistry,
    points: int,
    start: float = 0.0,
    end: float = 1.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Mean, min and max of each channel in ``points`` equal time steps of one event.

    ``start`` and ``end`` are fractions of the event, so a part can be enlarged.
    """
    samples = _samples(lf, cfg, channels, features)
    seconds = samples[cfg.timestamp_col].dt.epoch("us").to_numpy().astype(float)
    span = seconds.max() - seconds.min() if len(seconds) else 0.0
    position = (seconds - seconds.min()) / span if span else np.zeros(len(seconds))
    inside = (position >= start) & (position <= end)
    step = np.minimum(((position[inside] - start) / (end - start) * points).astype(int), points - 1)

    out: dict[str, dict[str, np.ndarray]] = {}
    for channel in channels:
        values = samples[channel].to_numpy()[inside]
        course = {k: np.full(points, np.nan) for k in ("mean", "min", "max")}
        for i in np.unique(step):
            here = values[(step == i) & np.isfinite(values)]
            if len(here):
                course["mean"][i], course["min"][i], course["max"][i] = (
                    here.mean(),
                    here.min(),
                    here.max(),
                )
        out[channel] = course
    return out


def centred(course: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A course with its own mean taken off, to show the shape without the level."""
    level = _nan(np.mean, course["mean"]) or 0.0
    return {label: line - level for label, line in course.items()}


def class_course(
    events: dict[str, pl.LazyFrame],
    chosen: dict[str, list[str]],
    cfg: Config,
    channels: list[str],
    features: FeatureRegistry,
    points: int,
    start: float = 0.0,
    end: float = 1.0,
    center: bool = False,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """The typical course per channel and class: median and quartiles over events.

    ``center`` takes each event's own mean off first, which shows a common shape that
    different operating levels would hide.
    """
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {c: {} for c in channels}
    for name, ids in chosen.items():
        courses = [
            event_course(events[i], cfg, channels, features, points, start, end) for i in ids
        ]
        for channel in channels:
            lines = np.array(
                [(centred(c[channel]) if center else c[channel])["mean"] for c in courses]
            )
            out[channel][name] = {
                label: np.array(
                    [_nan(lambda v, q=q: np.percentile(v, q), step) for step in lines.T]
                )
                for label, q in (("median", 50), ("p25", 25), ("p75", 75))
            }
    return out


# ── two channels at a time ───────────────────────────────────────────────────


def _lagged_correlation(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    """Correlation of ``a`` with ``b`` taken ``k`` samples later, for k = -max_lag..max_lag."""
    if a.std() == 0 or b.std() == 0:
        return np.full(2 * max_lag + 1, np.nan)
    a, b, n = (a - a.mean()) / a.std(), (b - b.mean()) / b.std(), len(a)
    forward = [np.dot(a[: n - k], b[k:]) / (n - k) for k in range(max_lag + 1)]
    backward = [np.dot(a[k:], b[: n - k]) / (n - k) for k in range(max_lag, 0, -1)]
    return np.array(backward + forward)


# A shared correlation below this says nothing useful about two channels.
WEAKEST_RELATION = 0.1


def _common_peak(curves: list[np.ndarray], max_lag: int) -> dict[str, float] | None:
    """The correlation that the events of a class share, or ``None`` if they share none.

    Any two smooth signals correlate within a single event at some lag, by chance and
    each time at another one. Averaged over events only a real relation is left, and how
    much the events scatter around the average tells the two apart.
    """
    if len(curves) < 3:
        return None
    values = np.array(curves)
    average = values.mean(axis=0)
    error = np.maximum(values.std(axis=0, ddof=1), 1e-9) / np.sqrt(len(values))
    limit = t.isf(0.001 / (2 * len(average)), len(values) - 1)  # every lag is a try
    peak = int(np.abs(average).argmax())
    if (np.abs(average) / error).max() < limit or abs(average[peak]) < WEAKEST_RELATION:
        return None
    return {
        "correlation": float(average[max_lag]),
        "peak_correlation": float(average[peak]),
        "peak_lag": peak - max_lag,
    }


def relations(
    events: dict[str, pl.LazyFrame],
    chosen: dict[str, list[str]],
    cfg: Config,
    channels: list[str],
    features: FeatureRegistry,
    max_lag: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """How each two channels move together, per class; pairs that differ first.

    Returns the pairs that are related in at least one class, and the names of the rest.
    """
    pairs = list(combinations(channels, 2))
    curves: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {
        pair: {name: [] for name in chosen} for pair in pairs
    }
    for name, ids in chosen.items():
        for event in ids:
            # A slower channel is null between its samples: hold its last value.
            filled = _samples(events[event], cfg, channels, features).select(
                pl.col(channels).fill_nan(None).forward_fill()
            )
            for a, b in pairs:
                pair = filled.select(a, b).drop_nulls()
                if len(pair) <= 3 * max_lag:
                    continue
                curve = _lagged_correlation(pair[a].to_numpy(), pair[b].to_numpy(), max_lag)
                if np.isfinite(curve).all():
                    curves[a, b][name].append(curve)

    rows, unrelated = [], []
    for a, b in pairs:
        by_class = curves[a, b]
        shared = {name: _common_peak(found, max_lag) for name, found in by_class.items()}
        if not any(shared.values()):
            unrelated.append(f"{a} ~ {b}")
            continue
        measured = {
            "correlation": {n: np.array([c[max_lag] for c in v]) for n, v in by_class.items()},
            "peak_lag": {
                n: np.array([float(np.abs(c).argmax() - max_lag) for c in v])
                for n, v in by_class.items()
            },
        }
        apart = {measure: _best_pair(values) for measure, values in measured.items()}
        best = max(apart, key=lambda m: apart[m][0])
        value, classes = apart[best]
        tries = len(pairs) * len(measured) * len(list(combinations(by_class, 2)))
        rows.append(
            {
                "channel_a": a,
                "channel_b": b,
                "by_class": {n: found or "not related" for n, found in shared.items()},
                "best_auc": value,
                "best_measure": best,
                "differs": classes is not None
                and _beyond_chance(value, *(len(by_class[c]) for c in classes), tries),
            }
        )
    return sorted(rows, key=lambda r: (not r["differs"], -r["best_auc"])), unrelated


# ── trying combinations ──────────────────────────────────────────────────────

SEARCH_LAGS = (0, 2, 5, 10, 20)
# Standard deviations of the AUC under chance. One candidate in 160 gets this far by
# luck, so few of the best dozen do.
BEYOND_LUCK = 2.5


def pair_expressions(operands: dict[str, str], lags: Iterable[int] = SEARCH_LAGS) -> dict[str, str]:
    """Every ratio and lagged product of two operands, as ``{name: expression}``.

    ``operands`` maps a name to the expression behind it, ``pl.col("load")`` for a
    plain channel.
    """

    def centred(x: str) -> str:
        return f"({x} - {x}.mean())"

    shifts = sorted({sign * lag for lag in lags for sign in (-1, 1)})
    grid = {}
    for (a, x), (b, y) in combinations(operands.items(), 2):
        grid[f"{a}__over__{b}"] = f"{x} / {y}"
        for lag in shifts:
            grid[f"{a}__x__{b}__{lag}"] = f"{centred(x)} * {centred(y)}.shift({lag})"
    return grid


def rank_candidates(
    table: pl.DataFrame,
    columns: list[str],
    class_col: str,
    pairs: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Rank table columns by how well each alone separates the class pairs.

    The best of hundreds looks good where it was picked, whatever it is worth. So the
    ranking uses half of the assets (``auc``) and ``check_auc`` is the same column
    on the other half, with the direction fixed: around 0.5, it was luck. ``holds``
    says whether ``check_auc`` is beyond what luck gives with that many events, and is
    ``None`` when there are too few to check.
    """
    assets = sorted(table["asset_id"].unique())
    first = table["asset_id"].is_in(assets[: len(assets) // 2]).to_numpy()
    classes = table[class_col].cast(pl.String).to_numpy()
    enough = all(
        min(np.sum(half & (classes == name)) for half in (first, ~first)) >= 2
        for pair in pairs
        for name in pair
    )
    picking, checking = (first, ~first) if enough else (np.ones(len(table), bool), None)

    rows = []
    for column in columns:
        values = table[column].cast(pl.Float64).to_numpy().astype(float)
        if not np.isfinite(values).all():
            continue
        picked, checked, spreads = [], [], []
        for a, b in pairs:
            is_a, is_b = classes == a, classes == b
            score = auc(values[picking & is_a], values[picking & is_b])
            if score is None:
                continue
            picked.append(max(score, 1 - score))
            if checking is not None:
                again = auc(values[checking & is_a], values[checking & is_b])
                checked.append(again if score >= 0.5 else 1 - again)
                n_a, n_b = np.sum(checking & is_a), np.sum(checking & is_b)
                spreads.append(np.sqrt((n_a + n_b + 1) / (12 * n_a * n_b)))
        if picked:
            rows.append(
                {
                    "column": column,
                    "auc": float(np.mean(picked)),
                    "check_auc": float(np.mean(checked)) if checked else None,
                    "holds": bool(np.mean(checked) >= 0.5 + BEYOND_LUCK * np.mean(spreads))
                    if checked
                    else None,
                }
            )
    return sorted(rows, key=lambda r: (-r["auc"], r["column"]))
