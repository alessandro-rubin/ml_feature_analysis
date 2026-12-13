"""What a channel shows beyond what its operating conditions explain.

A bearing is warm because the machine runs at full load on a summer day, or
because it is failing. Plain aggregates mix the two, and load and weather usually
move a channel far more than a fault does. :func:`make_residual` fits how the
channel follows its drivers and registers the rest as an ordinary per-sample
feature:

>>> fit = make_residual(events, cfg, "bearing_temp", ["power", "ambient_temp"],
...                     where=pl.col("power") > 0.05, registry=features)
>>> fit.explained            # share of the variation that the drivers account for
0.93

The choice of drivers is a judgement, and the important one: a channel that the fault
itself moves (the oil of the same gearbox) would explain the fault away.

The fit never looks at labels, and is robust, so that a minority of unusual samples
bends it only a little: the longer a change lasts, the more of it passes for normal.
Fitting on one class only would leak the label, as residuals are smallest on the
samples that were fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from tessa.config import Config
from tessa.features.batching import collect_batched
from tessa.features.builtins import on_own_samples
from tessa.features.registry import FeatureRegistry, FeatureSpec, default_registry

__all__ = ["ResidualFit", "make_residual"]

_Y, _ASSET = "__channel", "asset_id"

MAX_SAMPLES = 2_000_000


@dataclass(frozen=True)
class ResidualFit:
    """How a channel follows its drivers, and how well that holds.

    ``explained`` is the share of the variation within an asset that the drivers
    account for, measured on events left out of the fit (``None`` when no asset has two
    events). ``typical_error`` is the usual size of the residual, in
    the channel's unit. ``coefficients`` holds one list per asset, in the order of
    ``terms``; ``None`` stands for assets that were not fitted.
    """

    name: str
    channel: str
    drivers: tuple[str, ...]
    terms: tuple[str, ...]
    coefficients: dict[str | None, list[float]]
    explained: float | None
    typical_error: float
    n_samples: int


def _terms(drivers: list[str], memory: tuple[int, ...]) -> dict[str, pl.Expr]:
    """Level, curvature and recent past of each driver.

    A slower source is held at its last value. The recent past is there because
    temperatures trail the load.
    """
    terms = {"constant": pl.lit(1.0)}
    for driver in drivers:
        x = pl.col(driver).cast(pl.Float64)
        terms[driver] = x.forward_fill()
        terms[f"{driver}^2"] = x.forward_fill() ** 2
        for n in memory:
            past = on_own_samples(x.rolling_mean(n), driver).forward_fill()
            terms[f"{driver} over the last {n}"] = past
    return terms


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with Huber weights; columns are scaled, as squares run large."""
    scale = np.abs(x).max(axis=0)
    scale[scale == 0] = 1.0
    x = x / scale
    weight = np.ones(len(y))
    for _ in range(8):
        root = np.sqrt(weight)
        beta = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]
        off = np.abs(y - x @ beta)
        limit = 1.345 * 1.4826 * np.median(off)
        if limit == 0:
            break
        weight = np.minimum(1.0, limit / np.maximum(off, limit * 1e-9))
    return beta / scale


def _by_asset(assets: np.ndarray) -> dict[str, np.ndarray]:
    """The rows of each asset. One sort, however many assets there are."""
    order = np.argsort(assets, kind="stable")
    names, first = np.unique(assets[order], return_index=True)
    return {str(a): own for a, own in zip(names, np.split(order, first[1:]))}


def _fit_assets(
    x: np.ndarray, y: np.ndarray, assets: np.ndarray, when: np.ndarray
) -> dict[str | None, np.ndarray]:
    """Coefficients per asset, and common ones for all others.

    All assets share one response to the drivers and have their own level, except those
    that do respond differently: see :func:`_responds_differently`.
    """
    rows = _by_asset(assets)
    centred_x, centred_y = x[:, 1:].copy(), y.copy()
    for own in rows.values():
        centred_x[own] -= centred_x[own].mean(axis=0)
        centred_y[own] -= centred_y[own].mean()
    # Common slopes come from within the assets, whose levels differ.
    common = _fit(centred_x, centred_y)
    found: dict[str | None, np.ndarray] = {None: _with_level(common, x, y)}
    for asset, own in rows.items():
        if _responds_differently(x[own], y[own], when[own], common):
            found[str(asset)] = _fit(x[own], y[own])
        else:
            found[str(asset)] = _with_level(common, x[own], y[own])
    return found


def _with_level(slopes: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.r_[np.median(y - x[:, 1:] @ slopes), slopes]


def _responds_differently(
    x: np.ndarray, y: np.ndarray, when: np.ndarray, common: np.ndarray
) -> bool:
    """Whether a fit of its own predicts an asset's other periods better than the common one.

    On the samples it was made on it always does, also by taking a fault that came with
    the summer for a strong response to heat. So each quarter of the recording is
    predicted from the other three.
    """
    if len(y) < 40 * x.shape[1]:
        return False
    quarter = np.searchsorted(np.quantile(when, [0.25, 0.5, 0.75]), when, side="right")
    missed_own, missed_common = np.empty(len(y)), np.empty(len(y))
    for q in range(4):
        out = quarter == q
        if not 0 < out.sum() < len(y):
            return False
        missed_own[out] = y[out] - x[out] @ _fit(x[~out], y[~out])
        missed_common[out] = y[out] - x[out] @ _with_level(common, x[~out], y[~out])
    return bool(np.median(np.abs(missed_own)) < np.median(np.abs(missed_common)))


def _predict(
    coefficients: dict[str | None, np.ndarray], x: np.ndarray, assets: np.ndarray
) -> np.ndarray:
    out = np.empty(len(x))
    for asset, own in _by_asset(assets).items():
        out[own] = x[own] @ coefficients.get(asset, coefficients[None])
    return out


def _expected(coefficients: dict[str | None, np.ndarray], terms: list[pl.Expr]) -> pl.Expr:
    """The terms times the coefficients of the row's asset, or the common ones.

    The asset is searched in a sorted list, not looked up in a table made for every
    event, which took most of the time with thousands of assets.
    """
    common = coefficients[None]
    known = sorted(a for a in coefficients if a is not None)
    names, asset = pl.lit(pl.Series(known)), pl.col(_ASSET).cast(pl.String)
    place = names.search_sorted(asset).clip(0, len(known) - 1)
    fitted = names.gather(place) == asset
    expected = pl.lit(0.0)
    for i, term in enumerate(terms):
        own = pl.lit(pl.Series([float(coefficients[a][i]) for a in known])).gather(place)
        expected = expected + pl.when(fitted).then(own).otherwise(float(common[i])) * term
    return expected


def _explained(
    x: np.ndarray, y: np.ndarray, assets: np.ndarray, when: np.ndarray, left_out: np.ndarray
) -> float | None:
    """Share of the variation within assets that a fit on the other samples predicts."""
    if not left_out.any():
        return None
    fitted = _fit_assets(*(v[~left_out] for v in (x, y, assets, when)))
    x, y, assets = x[left_out], y[left_out], assets[left_out]
    total = sum(float(np.var(y[own]) * len(own)) for own in _by_asset(assets).values())
    missed = float(np.sum((y - _predict(fitted, x, assets)) ** 2))
    return 1 - missed / total if total > 0 else None


def make_residual(
    events: dict[str, pl.LazyFrame],
    cfg: Config,
    channel: str,
    drivers: list[str],
    *,
    where: pl.Expr | None = None,
    memory: tuple[int, ...] = (6, 36),
    name: str | None = None,
    registry: FeatureRegistry | None = None,
    samples_per_event: int = 200,
) -> ResidualFit:
    """Register ``channel`` minus what ``drivers`` lead one to expect.

    Assets share one response to the drivers and have their own level. One that
    responds differently gets its own fit, if that predicts left-out periods better. An
    asset that was not among ``events`` gets the common level, which can be off.

    Parameters
    ----------
    events : dict
        The events to fit on, as built by :func:`~tessa.dataset.builder.build`.
    channel : str
        Raw channel to explain.
    drivers : list of str
        Raw channels that set the operating conditions: load, speed, weather.
    where : pl.Expr, optional
        Only samples where this holds are fitted, and the feature is null elsewhere.
        A machine at standstill follows other rules than a running one.
    memory : tuple of int, default (6, 36)
        Also use each driver's mean over this many of its last samples. The feature is
        null until the longest of them is filled.
    name : str, optional
        Defaults to ``"<channel>__residual"``.
    registry : FeatureRegistry, optional
        Defaults to the process-wide registry.
    samples_per_event : int, default 200
        At most this many samples of an event enter the fit, evenly spaced. Fewer when
        there are so many events that the fit would take more than ``MAX_SAMPLES``.

    Raises
    ------
    ValueError
        If the channel is its own driver, or too few samples are left to fit.
    """
    if not drivers or channel in drivers:
        raise ValueError("Give at least one driver other than the channel itself.")
    name = name or f"{channel}__residual"
    terms = _terms(drivers, memory)
    y = pl.col(channel).cast(pl.Float64)
    samples_per_event = min(samples_per_event, max(MAX_SAMPLES // max(len(events), 1), 1))
    keep = pl.all_horizontal(pl.col(_Y, *terms).is_finite())
    thin = pl.int_range(pl.len()) % (pl.len() // samples_per_event + 1) == 0
    queries = [
        lf.select(
            pl.col(_ASSET).cast(pl.String),
            (pl.lit(True) if where is None else where).alias("__where"),
            pl.col(cfg.timestamp_col).to_physical().cast(pl.Float64).alias("__when"),
            y.alias(_Y),
            **terms,
        )
        .filter(pl.col("__where") & keep)
        .filter(thin)
        .with_columns(__event=pl.lit(i))
        for i, lf in enumerate(events.values())
    ]
    samples = pl.concat(collect_batched(queries, cfg))
    if samples.height < 10 * len(terms):
        raise ValueError(
            f"Only {samples.height} samples have {channel!r} and all drivers"
            + (" where the condition holds" if where is not None else "")
            + ": too few to fit. Use shorter `memory`, or other drivers."
        )
    x, values = samples.select(list(terms)).to_numpy(), samples[_Y].to_numpy()
    assets = samples[_ASSET].to_numpy()

    when = samples["__when"].to_numpy()
    coefficients = _fit_assets(x, values, assets, when)
    # Every other event of an asset checks a fit made on the rest.
    order = samples.select(pl.col("__event").rank("dense").over(_ASSET)).to_series()
    explained = _explained(x, values, assets, when, (order % 2 == 0).to_numpy())
    residual = values - _predict(coefficients, x, assets)

    expected = _expected(coefficients, list(terms.values()))
    rest = y - expected
    # Made once: the factory is called for every event.
    expression = rest if where is None else pl.when(where).then(rest)

    target = registry if registry is not None else default_registry()
    target.register(FeatureSpec(name=name, deps=(channel, *drivers), factory=lambda: expression))
    return ResidualFit(
        name=name,
        channel=channel,
        drivers=tuple(drivers),
        terms=tuple(terms),
        coefficients={a: [float(c) for c in fit] for a, fit in coefficients.items()},
        explained=explained,
        typical_error=float(1.4826 * np.median(np.abs(residual - np.median(residual)))),
        n_samples=samples.height,
    )
