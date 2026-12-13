"""Events for recordings nobody labelled: windows of equal length.

Every table is cut out of the recordings by a label table. Without labels,
:func:`regular_windows` writes one: a row per asset and window, with an empty
class column.

>>> windows = regular_windows(cfg, "1w")
>>> table = to_period(build(windows, cfg), cfg)     # one row per turbine and week
>>> Run(table, cfg=cfg).deviations()
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import polars as pl

from asset_loader import file_catalog, load_event

from tessa.config import Config

__all__ = ["recording", "regular_windows", "suggest_window"]


def recording(cfg: Config, asset: str) -> dict[str, datetime | timedelta] | None:
    """When an asset's data starts and ends, and the usual ``step`` between samples."""
    ts = pl.col(cfg.timestamp_col)
    stamps = load_event(asset, None, None, cfg).select(ts.cast(pl.Datetime("us")))
    row = stamps.select(first=ts.min(), last=ts.max(), step=ts.diff().median()).collect()
    found = row.row(0, named=True)
    return found if found["step"] else None


def suggest_window(recorded: dict[str, datetime | timedelta]) -> str:
    """The longest usual window that leaves enough of them, and enough samples in each.

    Long windows cover whole cycles of load and weather, and show smaller changes.
    """
    span, step = recorded["last"] - recorded["first"], recorded["step"]
    for every, length in _LENGTHS.items():
        if span / length >= 30 and length / step >= 30:
            return every
    return next((e for e, length in _LENGTHS.items() if span / length >= 10), "1h")


_LENGTHS = {
    "1w": timedelta(weeks=1),
    "1d": timedelta(days=1),
    "6h": timedelta(hours=6),
    "1h": timedelta(hours=1),
    "10m": timedelta(minutes=10),
}


def regular_windows(
    cfg: Config,
    every: str,
    *,
    assets: list[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    min_coverage: float = 0.5,
) -> pl.DataFrame:
    """Cut each asset's recording into windows of length ``every``.

    Windows start at round calendar times (midnight for ``"1d"``, Monday for
    ``"1w"``), the same for every asset. That makes assets comparable window by
    window, which is how the weather is told from a change in one of them.

    Parameters
    ----------
    cfg : Config
        Data layout and column names.
    every : str
        Window length in Polars duration syntax, e.g. ``"1d"`` or ``"1w"``. Long
        enough for a full cycle of whatever drives the signals, such as a day.
    assets : list of str, optional
        Defaults to every asset in the store.
    start, end : datetime, optional
        Only windows within this period.
    min_coverage : float, default 0.5
        Leave out windows with less than this fraction of the samples that their
        length and the asset's usual sampling step imply. Their number is warned about.

    Returns
    -------
    pl.DataFrame
        A label table for :func:`~tessa.dataset.builder.build`: the asset, ``start``,
        ``end`` (the last microsecond of the window) and an empty class column.

    Raises
    ------
    ValueError
        If no window has enough data.
    """
    if assets is None:
        assets = sorted(file_catalog(cfg)["asset_id"].unique())
    ts = pl.col(cfg.timestamp_col)
    parts = []
    for asset in assets:
        stamps = load_event(asset, start, end, cfg).select(ts.cast(pl.Datetime("us"))).collect()
        step = stamps.select(ts.diff().median()).item()
        if not step:  # fewer than two samples
            continue
        parts.append(
            stamps.group_by(ts.dt.truncate(every).alias("start"))
            .agg(samples=pl.len())
            .with_columns(next=pl.col("start").dt.offset_by(every))
            .select(
                pl.lit(asset).alias(cfg.asset_col),
                "start",
                (pl.col("next") - pl.duration(microseconds=1)).alias("end"),
                pl.lit(None, dtype=pl.String).alias(cfg.class_col),
                coverage=pl.col("samples") * step / (pl.col("next") - pl.col("start")),
            )
        )
    found = pl.concat(parts) if parts else pl.DataFrame(schema={"coverage": pl.Float64})
    kept = found.filter(pl.col("coverage") >= min_coverage)
    if kept.is_empty():
        raise ValueError(
            f"No window of {every!r} is covered to {min_coverage:.0%} by data: "
            "use shorter windows, or a lower min_coverage."
        )
    if dropped := found.height - kept.height:
        warnings.warn(
            f"regular_windows left out {dropped} of {found.height} windows with less than "
            f"{min_coverage:.0%} of the expected samples.",
            stacklevel=2,
        )
    return kept.drop("coverage").sort(cfg.asset_col, "start")
