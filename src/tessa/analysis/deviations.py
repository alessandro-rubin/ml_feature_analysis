"""Which asset changed, when, and in what? Without labels.

Every feature of a window is compared twice: with the same asset's usual value, and
with the other assets at the same time. The second comparison takes out what they
share, such as season, weather and demand, which otherwise dwarfs any fault. What is
left is measured in robust standard deviations, and consecutive unusual windows are
joined into one finding.

The threshold allows for how many windows and features were looked at, so data in which
nothing happened rarely gives a finding. Unlike the CUSUM of
:mod:`tessa.analysis.changepoint` it does not assume that one window is independent of
the one before, which smooth signals never are.

A finding says that an asset behaved differently, not that it was faulty: a replaced
sensor or a new setting shows up in the same way. And a change that lasts for most of
the recording becomes the asset's usual state.

All of this takes for granted that an asset has one usual state. It has not when the
features still follow load and season, or when it is recorded now and then under other
conditions each time. Then many windows are unusual on most assets, with or without a
fault. The result says so (``reliable``), and its findings are no changes to report.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student

from tessa.analysis.base import AnalysisContext, gaps_over_time, rows_over_time

__all__ = ["Deviations", "unusual"]

# Fewer windows than this do not show what is usual for an asset.
MIN_WINDOWS = 8
# With more than this share of a typical asset's windows unusual, "usual" means little.
MANY_UNUSUAL = 0.1
_MAD_TO_SD = 1.4826


def unusual(
    table: np.ndarray, peers: bool = True, leave_out: np.ndarray | None = None
) -> np.ndarray:
    """What sets each asset apart in ``table`` (times x assets), around zero.

    With ``peers``, that is the difference from the median of the *other* assets at the
    same time. Comparing with the median of all would make the middle asset exactly
    zero every time, and the usual scatter look smaller than it is.

    ``leave_out`` marks values that the others are not compared with.
    """
    if peers:
        # Levels first, or an asset that is missing at a time would shift the median.
        level = _levels(table)
        table = table - level
        fit = table if leave_out is None else np.where(leave_out, np.nan, table)
        table = table - _median_of_others(fit)
    return table - np.nanmedian(table, axis=0, keepdims=True)


def _median_of_others(table: np.ndarray) -> np.ndarray:
    """For every value, the median of its row without the value itself.

    Read off the sorted row, so that it takes no longer for a thousand assets than
    sorting them.
    """
    order = np.argsort(table, axis=1)  # missing values come last
    ordered = np.take_along_axis(table, order, axis=1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(table.shape[1])[None, :], axis=1)
    known = np.isfinite(table)
    left = known.sum(axis=1, keepdims=True) - known
    middle = []
    for at in ((left - 1) // 2, left // 2):
        at = np.maximum(at, 0)
        at = at + (known & (at >= rank))  # step over the value itself
        middle.append(np.take_along_axis(ordered, np.minimum(at, table.shape[1] - 1), axis=1))
    return np.where(left > 0, (middle[0] + middle[1]) / 2, np.nan)


def _furthest(z: np.ndarray, limit: float) -> np.ndarray:
    """Marks the most unusual asset at each time, if it is beyond the limit."""
    size = np.nan_to_num(np.abs(z))
    return (size == size.max(axis=1, keepdims=True)) & (size > limit)


def _levels(table: np.ndarray) -> np.ndarray:
    """The usual level per asset, next to what they share at each time (median polish)."""
    level = np.zeros((1, table.shape[1]))
    for _ in range(10):
        shared = np.nanmedian(table - level, axis=1, keepdims=True)
        level = np.nanmedian(table - shared, axis=0, keepdims=True)
    return level


def _spread(rest: np.ndarray, p: float) -> np.ndarray:
    """The usual size of a deviation per asset, as a standard deviation.

    It is the size common to all assets, and more for one that is noisier than most.
    How noisy an asset is shows in the steps from one window to the next: judged by the
    deviations themselves, an asset with a lasting change would pass as merely noisy.

    The size is an estimate, and from a smooth signal a poor one, since neighbouring
    windows repeat each other. It is therefore widened so that normal noise exceeds the
    threshold as often as ``p`` says.
    """
    common = np.nanmedian(np.abs(rest)) * _MAD_TO_SD
    steps = np.abs(np.diff(rest, axis=0))
    typical = np.nanmedian(steps) if np.isfinite(steps).any() else 0.0
    noisier = np.nanmedian(steps, axis=0) / typical if typical > 0 else np.ones(rest.shape[1])
    spread = common * np.fmax(noisier, 1.0)
    # The correlation of neighbours, from how often they share a sign. Per asset, then
    # the median: a lasting change on one asset is no sign of smooth signals.
    here, before = rest[1:], rest[:-1]
    known = np.isfinite(here) & np.isfinite(before)
    enough = known.sum(axis=0) >= 5
    if not enough.any():
        return spread
    same = (np.sign(here) == np.sign(before)) & known
    agree = np.median(same.sum(axis=0)[enough] / known.sum(axis=0)[enough])
    rho = float(np.clip(np.sin(np.pi * (agree - 0.5)), 0, 0.99))
    independent = np.isfinite(rest).sum() * (1 - rho**2) / (1 + rho**2)
    # A median deviation is worth 37% of as many squared ones.
    return spread * student.isf(p, max(0.37 * independent, 3)) / norm.isf(p)


def _stretches(z: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """``(first, last)`` of each run of unusual values on the same side.

    A run has a value beyond the threshold and goes on while values stay beyond half
    of it; one window in between that does not is tolerated.
    """
    found = []
    for side in (z, -z):
        near = np.flatnonzero(np.nan_to_num(side) > threshold / 2)
        if len(near):
            for run in np.split(near, np.flatnonzero(np.diff(near) > 2) + 1):
                if side[run].max() > threshold:
                    found.append((int(run[0]), int(run[-1])))
    return found


@dataclass
class Deviations:
    """Windows in which an asset differs from itself and from the others.

    Parameters
    ----------
    threshold : float, optional
        Robust standard deviations that count as unusual. By default as many as give
        a 5% chance of any finding in normally distributed noise of this size.
    min_assets : int
        Compare with the other assets where at least this many have data. With fewer
        assets in the table, each is only compared with itself: season and weather
        then show up as findings.
    features : list of str, optional
        Defaults to all numeric columns but ids and labels.

    The result holds ``findings`` (one per asset and period, the strongest first, with
    ``shift`` in the feature's own unit and ``peak_event`` the most unusual window),
    ``stretches`` (the same per feature) and ``windows`` (the most unusual feature of
    every window). ``reliable`` is false, and ``note`` says why, when too many windows are
    unusual for "usual" to mean something, or when most windows could not be judged.
    """

    name: str = "deviations"
    requires: tuple[str, ...] = ()
    needs_labels: str = "none"
    needs_rows: str = "over_time"
    threshold: float | None = None
    min_assets: int = 3
    features: list[str] | None = None

    def run(self, ctx: AnalysisContext) -> dict[str, Any]:
        df, rows, features = rows_over_time(ctx, self.features)
        if rows.time is None:
            raise ValueError("Deviations need a table with a time column.")
        asset_col = rows.asset or "asset_id"
        if rows.asset is None:
            df = df.assign(**{asset_col: "all"})
        grid = df.pivot_table(index=rows.time, columns=asset_col, values=features, aggfunc="mean")
        windows = df.groupby([rows.time, asset_col]).size().unstack()
        windows = windows.loc[:, windows.notna().sum() >= MIN_WINDOWS]
        if windows.empty:
            raise ValueError(f"No asset has the {MIN_WINDOWS} windows needed to see what is usual.")
        peers = windows.shape[1] >= self.min_assets
        alone = windows.notna().sum(axis=1) < self.min_assets if peers else None
        judged = windows.loc[~alone] if peers else windows
        assets, times = list(judged.columns), judged.index

        n_windows = int(judged.notna().to_numpy().sum())
        p = 0.025 / max(n_windows * len(features), 1)
        limit = self.threshold or float(norm.isf(p))

        scores, shifts, flat = {}, {}, 0
        for feature in features:
            values = np.array(grid[feature].reindex(index=times, columns=assets), dtype=float)
            values[~np.isfinite(values)] = np.nan
            with np.errstate(divide="ignore", invalid="ignore"), _quiet():
                rest = unusual(values, peers)
                spread = _spread(rest, p)
                # Where few assets have data, one that went astray makes the others look
                # unusual the other way round: compare them without it.
                astray = _furthest(rest / spread, limit) if peers else np.zeros(1)
                if astray.any():
                    rest = unusual(values, peers, leave_out=astray)
                    spread = _spread(rest, p)
            if not np.nanmax(spread, initial=0) > 0:
                flat += 1  # constant: nothing is unusual, or everything
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                scores[feature] = np.where(spread > 0, rest / spread, 0.0)
            shifts[feature] = rest

        step = pd.Series(times).diff().median()
        events = (
            df.set_index([asset_col, rows.time])[rows.event].sort_index()
            if rows.event and rows.independent
            else None
        )
        found = []
        recorded = judged.notna().to_numpy()
        for feature, z in scores.items():
            for i in np.flatnonzero((np.abs(np.nan_to_num(z)) > limit).any(axis=0)):
                asset, here = assets[i], np.flatnonzero(recorded[:, i])
                for first, last in _stretches(z[here, i], limit):
                    span = here[first : last + 1]
                    size = z[span, i]
                    peak = int(np.nanargmax(np.abs(size)))
                    found.append(
                        {
                            asset_col: asset,
                            "start": times[span[0]],
                            "end": times[span[-1]] + step,
                            "n_windows": len(span),
                            "feature": feature,
                            "shift": float(np.nanmean(shifts[feature][span, i])),
                            "mean_z": float(np.nanmean(size)),
                            "peak_z": float(size[peak]),
                            "lasts_to_the_end": bool(span[-1] == here[-1]),
                            "peak_event": None
                            if events is None
                            else np.atleast_1d(events.loc[(asset, times[span[peak]])])[0],
                            "strength": float(abs(np.nanmean(size)) * np.sqrt(len(span))),
                        }
                    )
        by_window = _by_window(scores, judged, asset_col, limit)
        flagged = (by_window["n_unusual"] > 0).groupby(by_window[asset_col]).mean()
        # Of the typical asset: a fault on one of them can well fill half its recording.
        unusual_share = float(flagged.median()) if len(flagged) else 0.0
        n_alone = int(windows.loc[alone].notna().to_numpy().sum()) if peers else 0
        doubts = _doubts(unusual_share, n_windows, n_alone, windows.shape[1])
        for doubt in doubts:
            warnings.warn(f"deviations: {doubt}.", stacklevel=2)

        columns = [asset_col, "start", "end", "n_windows", "feature", "shift", "mean_z", "peak_z"]
        columns += ["lasts_to_the_end", "peak_event", "strength"]
        stretches = pd.DataFrame(found, columns=columns).sort_values("strength", ascending=False)
        stretches = stretches.reset_index(drop=True)
        return {
            "findings": _join(stretches, asset_col),
            "stretches": stretches,
            "windows": by_window,
            "threshold": limit,
            "compared_with": "itself and the other assets at the same time"
            if peers
            else "itself only: season and weather are not taken out",
            "n_assets": len(assets),
            "n_windows": n_windows,
            "n_windows_without_peers": n_alone,
            "typical_share_unusual": unusual_share,
            "reliable": not doubts,
            "n_features": len(scores),
            "n_features_constant": flat,
            **gaps_over_time(df, features),
            "note": "; ".join(
                [*doubts, "a finding is a change in behaviour, not necessarily a fault"]
            ),
        }


def _doubts(unusual_share: float, n_windows: int, n_alone: int, n_assets: int) -> list[str]:
    """Why the findings may not mean what they say."""
    doubts = []
    if unusual_share > MANY_UNUSUAL:
        doubts.append(
            f"the typical asset is unusual in {unusual_share:.0%} of its windows, too often for "
            "changes: either the features still follow load or season, which make_residual "
            "takes out, or the recordings were made under different conditions. Do not report "
            "these findings as changes"
        )
    if n_alone > n_windows:
        doubts.append(
            f"only {n_windows} of {n_windows + n_alone} windows were judged, as the assets are "
            f"seldom recorded at the same time. min_assets={n_assets + 1} compares each asset "
            "with itself only"
        )
    return doubts


def _join(stretches: pd.DataFrame, asset_col: str) -> pd.DataFrame:
    """One finding per asset and period, under its strongest feature.

    A change usually shows in several features at once. A weaker stretch belongs to a
    stronger one on the same asset when they share at least half of the shorter one.
    """
    rows = {}
    for _, own in stretches.groupby(asset_col, sort=False):
        start, end = own["start"].to_numpy(), own["end"].to_numpy()
        feature, free = own["feature"].to_numpy(), np.ones(len(own), dtype=bool)
        for i in range(len(own)):  # the strongest first
            if not free[i]:
                continue
            shared = np.minimum(end, end[i]) - np.maximum(start, start[i])
            shorter = np.minimum(end - start, end[i] - start[i])
            same = free & (shared >= shorter / 2) & (np.arange(len(own)) >= i)
            free &= ~same
            also = list(dict.fromkeys(f for f in feature[same] if f != feature[i]))
            rows[own.index[i]] = own.iloc[i].drop("strength").to_dict() | {
                "n_features": 1 + len(also),
                "also_in": ", ".join(also[:8]),
            }
    columns = [c for c in stretches.columns if c != "strength"] + ["n_features", "also_in"]
    return pd.DataFrame([rows[i] for i in sorted(rows)], columns=columns)


def _by_window(
    scores: dict[str, np.ndarray], judged: pd.DataFrame, asset_col: str, limit: float
) -> pd.DataFrame:
    """The most unusual feature of every window, the most unusual window first."""
    columns = [asset_col, "time", "feature", "z", "n_unusual"]
    if not scores:
        return pd.DataFrame(columns=columns)
    names = np.array(list(scores))
    z = np.nan_to_num(np.stack(list(scores.values())))
    top = np.abs(z).argmax(axis=0)
    t, a = np.nonzero(judged.notna().to_numpy())
    table = pd.DataFrame(
        {
            asset_col: judged.columns.to_numpy()[a],
            "time": judged.index.to_numpy()[t],
            "feature": names[top[t, a]],
            "z": z[top[t, a], t, a],
            "n_unusual": (np.abs(z[:, t, a]) > limit).sum(axis=0),
        }
    )
    return table.sort_values("z", key=np.abs, ascending=False).reset_index(drop=True)


@contextmanager
def _quiet() -> Iterator[None]:
    """Without numpy's warnings about times and assets that have no value."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN", category=RuntimeWarning)
        yield
