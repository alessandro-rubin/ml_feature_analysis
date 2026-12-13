"""Exploratory relations between channels: lagged association + MI network.

Both analyses are **exploratory** — they surface *predictive association*,
not proven causation, and their outputs say so explicitly.

- `LaggedRelations` — cross-correlation over a lag grid between a
  ``reference`` channel and every other channel (or all pairs when no
  reference is given), within each event or asset. The channel that moves
  first is named as ``leading``: one that leads the reference is a candidate
  early-warning signal.
- `MutualInfoNetwork` — pairwise mutual information between features,
  catching nonlinear/monotone dependences Spearman misses. O(p²) MI
  estimates, so features are capped (top-variance) by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from tessa.analysis.base import (
    MIN_SHARED_ROWS,
    AnalysisContext,
    gaps_over_time,
    prepare_xy,
    rows_over_time,
)


def lagged_correlations(x: np.ndarray, y: np.ndarray, max_lag: int) -> pd.DataFrame:
    """Pearson correlation of ``x[t]`` vs ``y[t+lag]`` for each lag.

    Positive lag = x leads y. Rows with non-finite values are dropped
    pairwise per lag. NaN for lags of a third of the length or more.
    """
    return _correlate(x, y, _lagged_rows([np.arange(len(x))], max_lag))


LaggedRows = list[tuple[int, np.ndarray, np.ndarray]]


def _lagged_rows(series: list[np.ndarray], max_lag: int) -> LaggedRows:
    """``(lag, rows of x, rows of y)`` per lag, pairing rows within a series only.

    ``series`` holds the row numbers of each separate series, in time order. A series
    has no say on lags of a third of its length or more: the few pairs left there
    compare its start with its end, which correlates by itself.
    """
    out = []
    for lag in range(-max_lag, max_lag + 1):
        long_enough = [rows for rows in series if len(rows) > 3 * abs(lag)]
        early = [rows[: len(rows) - abs(lag)] for rows in long_enough]
        late = [rows[abs(lag) :] for rows in long_enough]
        x_rows, y_rows = (early, late) if lag >= 0 else (late, early)
        none = [np.empty(0, dtype=int)]
        out.append((lag, np.concatenate(x_rows or none), np.concatenate(y_rows or none)))
    return out


def _without_level(values: np.ndarray, series: list[np.ndarray]) -> np.ndarray:
    """``values`` with each series' own mean taken off.

    Assets run at different levels. Pooled as they are, any two channels that are
    both higher on one asset correlate, at every lag.
    """
    out = np.asarray(values, dtype=float).copy()
    for rows in series:
        own = out[rows]
        known = own[np.isfinite(own)]
        if len(known):
            # A constant is exactly zero then, not a rounding error that correlates.
            out[rows] = own - known.mean() if np.ptp(known) > 0 else own - own
    return out


def _correlate(x: np.ndarray, y: np.ndarray, lagged: LaggedRows) -> pd.DataFrame:
    rows = []
    for lag, x_rows, y_rows in lagged:
        a, b = x[x_rows], y[y_rows]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
            corr = float("nan")
        else:
            corr = float(np.corrcoef(a[m], b[m])[0, 1])
        rows.append({"lag": lag, "correlation": corr})
    return pd.DataFrame(rows)


@dataclass
class LaggedRelations:
    """Strongest lagged correlation per pair of channels.

    One row per pair: ``following`` trails ``leading`` by ``best_lag`` rows (with a
    ``best_lag`` of 0, neither leads). Rows are paired within an event, or within an
    asset for a table without ``event_id``, and differences in level between those do
    not count as correlation.
    """

    name: str = "lagged_relations"
    requires: tuple[str, ...] = ()
    needs_labels: str = "none"
    needs_rows: str = "over_time"
    reference: str | None = None  # channel to relate everything to
    max_lag: int = 24
    max_channels: int = 30
    channels: list[str] | None = None

    def run(self, ctx: AnalysisContext) -> dict[str, Any]:
        df, kind, channels = rows_over_time(ctx, self.channels)
        if self.reference is not None and self.reference not in channels:
            raise ValueError(f"reference {self.reference!r} not a numeric channel")
        if len(channels) > self.max_channels and self.reference is None:
            raise ValueError(
                f"{len(channels)} channels would make "
                f"{len(channels) * (len(channels) - 1) // 2} pairs; pass "
                "`reference=` or `channels=[...]` (or raise max_channels)."
            )

        pairs = (
            [(self.reference, c) for c in channels if c != self.reference]
            if self.reference is not None
            else list(combinations(channels, 2))
        )

        # Time runs on within an event, or within an asset, but not from one to the next.
        series = (
            [np.arange(len(df))]
            if kind.series is None
            else list(df.groupby(kind.series, sort=False).indices.values())
        )
        lagged = _lagged_rows(series, self.max_lag)
        values = {
            c: _without_level(df[c].to_numpy(dtype=float), series)
            for c in dict.fromkeys(c for pair in pairs for c in pair)
        }

        rows = []
        for a, b in pairs:
            lc = _correlate(values[a], values[b], lagged)
            if lc["correlation"].notna().any():
                best = lc.iloc[lc["correlation"].abs().idxmax()]
                lag = int(best["lag"])
                rows.append(
                    {
                        "leading": a if lag >= 0 else b,
                        "following": b if lag >= 0 else a,
                        "best_lag": abs(lag),
                        "correlation_at_best_lag": float(best["correlation"]),
                        "correlation_at_zero": float(lc.loc[lc["lag"] == 0, "correlation"].iloc[0]),
                    }
                )
        table = (
            pd.DataFrame(rows)
            .sort_values("correlation_at_best_lag", key=abs, ascending=False)
            .reset_index(drop=True)
            if rows
            else pd.DataFrame(
                columns=[
                    "leading",
                    "following",
                    "best_lag",
                    "correlation_at_best_lag",
                    "correlation_at_zero",
                ]
            )
        )
        return {
            "table": table,
            "max_lag": self.max_lag,
            **gaps_over_time(df, channels),
            "note": "exploratory: lagged association, not causation",
        }


@dataclass
class MutualInfoNetwork:
    name: str = "mi_network"
    requires: tuple[str, ...] = ()
    needs_labels: str = "none"
    max_features: int = 30  # MI is O(p^2); cap by variance
    edge_threshold: float = 0.2  # bits; edges below are dropped
    mi_neighbors: int = 3
    nulls: str = "by_feature"

    def _with_gaps(self, Xv: np.ndarray, seed: int) -> np.ndarray:
        """Like one call per target, but every pair on the rows that have both."""
        p = Xv.shape[1]
        mi = np.full((p, p), np.nan)
        known = np.isfinite(Xv)
        for i, j in combinations(range(p), 2):
            rows = known[:, i] & known[:, j]
            if rows.sum() < min(MIN_SHARED_ROWS, len(Xv)):
                continue
            for a, b in ((i, j), (j, i)):
                mi[a, b] = mutual_info_regression(
                    Xv[rows][:, [a]], Xv[rows, b], n_neighbors=self.mi_neighbors, random_state=seed
                )[0]
        np.fill_diagonal(mi, 0.0)
        return mi

    def run(self, ctx: AnalysisContext) -> dict[str, Any]:
        prep = prepare_xy(ctx, ignore_target=True, nulls=self.nulls)
        X = prep.X
        if X.shape[1] > self.max_features:
            keep = X.var().sort_values(ascending=False).head(self.max_features).index.tolist()
            X = X[keep]
        cols = list(X.columns)
        Xv = X.to_numpy(dtype=float)

        p = len(cols)
        gaps = np.isnan(Xv).any()
        mi = self._with_gaps(Xv, ctx.cfg.random_state) if gaps else np.zeros((p, p))
        for j in range(0 if gaps else p):
            others = [i for i in range(p) if i != j]
            vals = mutual_info_regression(
                Xv[:, others],
                Xv[:, j],
                n_neighbors=self.mi_neighbors,
                random_state=ctx.cfg.random_state,
            )
            for i, v in zip(others, vals):
                mi[i, j] = v
        mi = (mi + mi.T) / 2  # symmetrize the kNN estimate

        matrix = pd.DataFrame(mi, index=cols, columns=cols)
        iu = np.triu_indices(p, k=1)
        edges = pd.DataFrame(
            {
                "feature_a": np.asarray(cols)[iu[0]],
                "feature_b": np.asarray(cols)[iu[1]],
                "mutual_info": mi[iu],
            }
        )
        edges = (
            edges[edges["mutual_info"] >= self.edge_threshold]
            .sort_values("mutual_info", ascending=False)
            .reset_index(drop=True)
        )
        return {
            "matrix": matrix,
            "edges": edges,
            "n_features_used": p,
            "n_pairs_unknown": int(np.isnan(mi).sum()) // 2,
            "note": "exploratory: dependence structure, not causation",
            **prep.report.as_result(),
        }
