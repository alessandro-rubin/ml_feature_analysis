"""Analysis protocol, context, and DAG runner."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Protocol, get_args

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from tessa.config import Config

# Fewer rows than this in which two features both have a value say nothing about the pair.
MIN_SHARED_ROWS = 10

LabelFilter = dict[str, list] | Callable[[pl.DataFrame], pl.DataFrame] | None


def id_cols_for(cfg: Config) -> tuple[str, ...]:
    """Identifier columns that must never become features.

    ``"asset_id"`` is the name :mod:`tessa.dataset.builder` stamps onto every
    event, while ``cfg.asset_col`` is the name the *label table* uses. They
    coincide by default but not when the user sets ``Config(asset_col="vin")``
    and brings their own aggregate table — so both are excluded. A numeric
    asset identifier leaking into ``X`` would otherwise let a model memorise
    the asset instead of learning from the signal.
    """
    return tuple(dict.fromkeys(("event_id", cfg.asset_col, "asset_id")))


def asset_column(columns: Iterable[str], cfg: Config) -> str | None:
    """The column that holds the asset id in a table, or ``None`` without one."""
    present = set(columns)
    return next((c for c in id_cols_for(cfg) if c != "event_id" and c in present), None)


@dataclass(frozen=True)
class Rows:
    """What one row of an analysis table is.

    A table of events and a table of windows look alike, but what is sound on one is
    not on the other: windows of one event are no independent observations, and
    events without an order in time have no changepoints. Every analysis takes the
    answer from here (:attr:`AnalysisContext.rows`) instead of guessing by itself.

    ``event``, ``asset`` and ``time`` are column names, ``None`` when the table has no
    such column. ``independent`` is false when events have several rows each.
    ``over_time`` says whether consecutive rows of a series are consecutive in time;
    ``None`` when the table does not tell, as for a frame without ids and timestamps.
    """

    event: str | None
    asset: str | None
    time: str | None
    independent: bool
    over_time: bool | None

    @property
    def series(self) -> str | None:
        """The column that tells separate time series apart."""
        return self.asset if self.independent or self.event is None else self.event

    @classmethod
    def of(cls, df: pl.DataFrame, cfg: Config) -> "Rows":
        event = "event_id" if "event_id" in df.columns else None
        asset = asset_column(df.columns, cfg)
        time = next((c for c in (cfg.timestamp_col, "event_start") if c in df.columns), None)
        independent = event is None or df[event].n_unique() == df.height
        if time is None:
            over_time = None if event is None else False
        elif time == cfg.timestamp_col:
            over_time = True
        else:
            over_time = independent and _regular(df, asset, time)
        return cls(event, asset, time, independent, over_time)


def _regular(df: pl.DataFrame, asset: str | None, time: str) -> bool:
    """Whether most rows follow the one before at the smallest distance: a regular grid."""
    steps = pl.col(time).sort().diff()
    found = df.select(steps.over(asset, mapping_strategy="explode") if asset else steps)
    found = found.to_series().drop_nulls()
    return len(found) > 0 and bool((found == found.min()).mean() > 0.5)


def seeded(params: dict, cfg: Config) -> dict:
    """Return ``params`` with ``random_state`` filled from ``cfg`` if unset.

    Estimator param dicts default to ``random_state=None`` so that
    ``Config.random_state`` is the single source of reproducibility; an
    explicit value in ``params`` always wins.
    """
    out = dict(params)
    if out.get("random_state") is None:
        out["random_state"] = cfg.random_state
    return out


NullKind = Literal["auto", "keep", "drop_rows", "drop_features", "largest_block", "impute_median"]


@dataclass(frozen=True)
class NullPolicy:
    """What :func:`prepare_xy` does about missing values in the feature matrix.

    kind:
      - ``"auto"`` (default) — what suits the analysis and the data. A gap stays a gap
        where the analysis can live with it: random forests and boosting take it as it
        is, and an analysis of one feature at a time uses the rows that have the
        feature. An analysis that needs complete rows drops the incomplete ones as long
        as they are few (``warn_row_drop_frac``), and takes the ``"largest_block"``
        otherwise.
      - ``"keep"`` — leave gaps as they are; an error for analyses that cannot.
      - ``"drop_rows"`` — drop every row with a missing feature. When machines have
        different sensors, that can be all of them.
      - ``"drop_features"`` — drop features whose missing fraction exceeds
        ``max_feature_null_frac``, then the rows that still have a gap.
      - ``"largest_block"`` — drop the features with the most gaps, as many as leave
        the largest complete table (rows times features), then the rows with a gap.
      - ``"impute_median"`` — fill gaps with the median of the feature. The only kind
        that makes up values.

    Under every kind, features that are missing on *every* row are dropped first (with a
    :class:`UserWarning`), and so are rows without a *target*. What was done is in the
    :class:`PreparationReport`, and under ``missing_values`` in every result.
    """

    kind: NullKind = "auto"
    max_feature_null_frac: float = 0.5
    warn_row_drop_frac: float = 0.2

    def __post_init__(self) -> None:
        if self.kind not in get_args(NullKind):
            raise ValueError(f"Unknown null policy {self.kind!r}; one of {get_args(NullKind)}.")

    @classmethod
    def of(cls, policy: "NullPolicy | str | None") -> "NullPolicy":
        """A policy from its ``kind`` alone, or as it is."""
        if isinstance(policy, NullPolicy):
            return policy
        return cls() if policy is None else cls(policy)


@dataclass(frozen=True)
class PreparationReport:
    """What :func:`prepare_xy` did to the data — never silent.

    ``strategy`` is what was done in the end: a ``kind`` of :class:`NullPolicy`,
    ``"by_feature"`` for gaps kept by an analysis of one feature at a time, or ``"none"``
    when nothing was missing.
    """

    policy: NullPolicy
    strategy: str
    n_rows_in: int
    n_rows_out: int
    n_rows_dropped_null_target: int
    n_rows_dropped_null_features: int
    n_features_in: int
    dropped_features: dict[str, float]  # name -> null fraction
    imputed_features: dict[str, float]  # name -> null fraction imputed
    feature_null_fracs: dict[str, float]  # offenders only (frac > 0)
    assets_left_out: tuple[str, ...] = ()  # not one row of these is left

    def summary(self) -> str:
        """One sentence: what was missing, and what was done about it."""
        rows = self.n_rows_in - self.n_rows_dropped_null_target
        gaps = len(self.feature_null_fracs)
        empty = sum(f >= 1 for f in self.dropped_features.values())
        sparse = _count(len(self.dropped_features) - empty, "feature")
        gaps_left = f"{gaps - empty} of {_count(self.n_features_in, 'feature')} with gaps"
        rows_lost = f"{self.n_rows_dropped_null_features} of {_count(rows, 'row')} left out"
        said = {
            "none": "none",
            "keep": f"kept as they are, the model allows for them; {gaps_left}",
            "by_feature": f"each feature judged on the rows that have it; {gaps_left}",
            "drop_rows": f"{rows_lost}, those with a gap",
            "drop_features": f"{sparse} with many gaps left out, then {rows_lost}",
            "largest_block": f"{sparse} with the most gaps left out, as incomplete rows "
            f"alone would cost too many; then {rows_lost}",
            "impute_median": "filled with the median in "
            + _count(len(self.imputed_features), "feature"),
        }[self.strategy]
        if empty:
            said += f"; {_count(empty, 'feature')} without any value left out"
        if self.n_rows_dropped_null_target:
            said += f"; {_count(self.n_rows_dropped_null_target, 'row')} without a label left out"
        if self.assets_left_out:
            said += (
                f"; nothing left of {_shortened(self.assets_left_out)}: use channels that all "
                "assets have to keep them"
            )
        return said

    def as_result(self) -> dict[str, Any]:
        """The entries that every analysis adds to its result."""
        out: dict[str, Any] = {
            "missing_values": self.summary(),
            "missing_strategy": self.strategy,
            "n_rows_used": self.n_rows_out,
            "n_rows_dropped": self.n_rows_in - self.n_rows_out,
        }
        if self.dropped_features:
            out["features_left_out"] = list(self.dropped_features)
        if self.assets_left_out:
            out["assets_left_out"] = list(self.assets_left_out)
        return out


def _count(n: int, what: str) -> str:
    return f"{n} {what}" + ("" if n == 1 else "s")


def _shortened(names: Iterable[str], most: int = 5) -> str:
    names = list(names)
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


@dataclass
class AnalysisContext:
    """Shared state for a chain of analyses.

    `df` is typically the period-aggregate (one row per event).
    `target_col` is the label column being explained / predicted; ``None``
    puts the context in unsupervised mode (label-requiring analyses are
    skipped by :func:`run_analyses`).
    `label_filter` restricts rows (e.g. {"class": ["TP", "FP"]}).
    `stratify_by` is consumed by the Stratified wrapper, not by base analyses.
    `results` accumulates outputs keyed by analysis name, and `skipped` the reason why an
    analysis was not run.
    `null_policy` governs what is done about missing values in the features.
    `label_cols` are label-metadata columns (e.g. the ``label_cols`` of the
    :class:`~tessa.dataset.EventFrames` the table was built from): kept in
    `df` for filtering and stratifying, but never used as features, whatever
    their dtype. A numeric label column (a severity score, a work-order ID)
    would otherwise let a model read the label instead of the signal.
    """

    df: pl.DataFrame
    cfg: Config
    target_col: str | None = None
    label_filter: LabelFilter = None
    stratify_by: str | None = None
    output_dir: str | None = None
    results: dict[str, Any] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    null_policy: NullPolicy = field(default_factory=NullPolicy)
    label_cols: tuple[str, ...] = ()
    _xy_cache: dict[tuple, "PreparedXY"] = field(default_factory=dict, repr=False)

    def filtered(self) -> pl.DataFrame:
        if self.label_filter is None:
            return self.df
        if callable(self.label_filter):
            return self.label_filter(self.df)
        out = self.df
        for col, allowed in self.label_filter.items():
            out = out.filter(pl.col(col).is_in(allowed))
        return out

    @property
    def rows(self) -> Rows:
        """What one row of the (filtered) table is."""
        return Rows.of(self.filtered(), self.cfg)

    def invalidate_cache(self) -> None:
        """Clear cached prepared matrices (call after mutating `df`)."""
        self._xy_cache.clear()


@dataclass
class PreparedXY:
    X: pd.DataFrame
    y: np.ndarray | None
    feature_cols: list[str]
    class_names: list[str]
    encoder: LabelEncoder | None
    report: PreparationReport | None = None
    ids: pd.DataFrame | None = None  # event_id / asset_id rows aligned to X
    row_index: np.ndarray | None = None  # positions in the filtered frame


def prepare_xy(
    ctx: AnalysisContext,
    drop_cols: tuple[str, ...] = (),
    policy: NullPolicy | None = None,
    ignore_target: bool = False,
    nulls: str = "complete",
) -> PreparedXY:
    """Filter, see to missing values, split into numeric X and encoded y.

    With ``ctx.target_col is None`` (or ``ignore_target=True``) no label is
    required: ``y``/``encoder`` come back ``None``, no rows are dropped for
    null targets, and the target column (if present) is still excluded
    from the features.

    ``nulls`` says what the caller can work with (see :attr:`Analysis.nulls`): with
    ``"keep"`` and ``"by_feature"``, ``X`` can hold NaN unless the policy rules it out.

    Results are cached on the context (keyed by ``drop_cols``, policy, target
    handling and ``nulls``) so chained analyses share one preparation instead of
    redoing the polars -> pandas conversion and null handling each time.

    Raises
    ------
    ValueError
        If no row is left, or the policy keeps gaps that the caller cannot work with.
    """
    pol = policy or ctx.null_policy
    use_target = ctx.target_col is not None and not ignore_target
    cache_key = (tuple(sorted(drop_cols)), pol, use_target, nulls)
    cached = ctx._xy_cache.get(cache_key)
    if cached is not None:
        return cached

    df = ctx.filtered().to_pandas()
    n_in = len(df)

    target = ctx.target_col
    ids_known = id_cols_for(ctx.cfg)
    drop = set(drop_cols) | set(ids_known) | set(ctx.label_cols) | {ctx.cfg.timestamp_col}
    if target is not None:
        drop.add(target)

    id_cols = [c for c in ids_known if c in df.columns]
    feature_cols = [c for c in df.select_dtypes(include="number").columns if c not in drop]
    X = df[feature_cols].copy()
    ids = df[id_cols].copy() if id_cols else None

    n_null_target = 0
    if use_target:
        y_raw = df[target]
        target_mask = y_raw.notna()
        n_null_target = int((~target_mask).sum())
        X = X[target_mask]
        y_raw = y_raw[target_mask]
        if ids is not None:
            ids = ids[target_mask]
    else:
        y_raw = None

    null_fracs = X.isna().mean()
    offenders = {c: float(f) for c, f in null_fracs.items() if f > 0}
    dropped_features: dict[str, float] = {}
    imputed_features: dict[str, float] = {}

    # An all-null feature holds no information under any policy, and under
    # "drop_rows" it would take every row with it: drop it first, loudly.
    # (On an empty frame the null fraction is NaN, so nothing matches.)
    all_null = {c: f for c, f in offenders.items() if f >= 1.0}
    if all_null:
        warnings.warn(
            f"prepare_xy dropped {len(all_null)} feature column(s) that are null "
            f"for every row: {', '.join(all_null)}. Per-sample features of a "
            "slower source are a common cause; see tessa.features.builtins.",
            stacklevel=2,
        )
        X = X.drop(columns=list(all_null))
    dropped_features.update(all_null)

    gaps = X.isna()
    strategy = _strategy(pol, nulls, gaps)
    if strategy == "drop_features":
        too_sparse = [c for c in X.columns if offenders.get(c, 0) > pol.max_feature_null_frac]
    elif strategy == "largest_block":
        too_sparse = _outside_largest_block(gaps)
        strategy = "largest_block" if too_sparse else "drop_rows"
    else:
        too_sparse = []
    X = X.drop(columns=too_sparse)
    dropped_features.update({c: offenders[c] for c in too_sparse})
    if strategy == "impute_median":
        imputed_features = {c: f for c, f in offenders.items() if c not in dropped_features}
        X = X.fillna(X.median(numeric_only=True))

    if strategy in ("keep", "by_feature"):
        # A row without a single value says nothing.
        row_mask = X.notna().any(axis=1) if X.shape[1] else pd.Series(True, index=X.index)
    else:
        row_mask = X.notna().all(axis=1)
    n_null_rows = int((~row_mask).sum())
    X = X[row_mask]
    row_index = X.index.to_numpy()
    X = X.reset_index(drop=True)
    if y_raw is not None:
        y_raw = y_raw[row_mask].reset_index(drop=True)
    assets_left_out: tuple[str, ...] = ()
    if ids is not None:
        if (col := asset_column(ids.columns, ctx.cfg)) is not None and n_null_rows:
            gone = set(ids[col].dropna()) - set(ids.loc[row_mask, col].dropna())
            assets_left_out = tuple(sorted(map(str, gone)))
        ids = ids[row_mask].reset_index(drop=True)

    report = PreparationReport(
        policy=pol,
        strategy=strategy,
        n_rows_in=n_in,
        n_rows_out=len(X),
        n_rows_dropped_null_target=n_null_target,
        n_rows_dropped_null_features=n_null_rows,
        n_features_in=len(feature_cols),
        dropped_features=dropped_features,
        imputed_features=imputed_features,
        feature_null_fracs=offenders,
        assets_left_out=assets_left_out,
    )
    if not len(X):
        raise ValueError(_nothing_left(report, ctx, gaps))
    if (n_in - len(X)) / n_in > pol.warn_row_drop_frac or too_sparse:
        warnings.warn(
            f"prepare_xy dropped {n_in - len(X)}/{n_in} rows and {len(dropped_features)} of "
            f"{len(feature_cols)} features. Missing values: {report.summary()}.",
            stacklevel=2,
        )

    if y_raw is not None:
        enc = LabelEncoder()
        y = enc.fit_transform(y_raw)
        class_names = [str(c) for c in enc.classes_]
    else:
        enc = None
        y = None
        class_names = []
    prep = PreparedXY(
        X=X,
        y=y,
        feature_cols=list(X.columns),
        class_names=class_names,
        encoder=enc,
        report=report,
        ids=ids,
        row_index=row_index,
    )
    ctx._xy_cache[cache_key] = prep
    return prep


def _strategy(pol: NullPolicy, nulls: str, gaps: pd.DataFrame) -> str:
    """What to do about ``gaps`` for a caller that can work with ``nulls``."""
    incomplete = gaps.any(axis=1).mean() if len(gaps) else 0.0
    if not incomplete > 0:
        return "none"
    if pol.kind == "keep" and nulls == "complete":
        raise ValueError(
            f"This analysis needs complete rows, and {incomplete:.0%} of them have a missing "
            "value, which the null policy 'keep' leaves in. Use 'auto' or another policy."
        )
    if pol.kind == "keep" or (pol.kind == "auto" and nulls != "complete"):
        return nulls
    if pol.kind != "auto":
        return pol.kind
    return "drop_rows" if incomplete <= pol.warn_row_drop_frac else "largest_block"


def _outside_largest_block(gaps: pd.DataFrame) -> list[str]:
    """The features to leave out for the largest table (rows x features) without gaps.

    Features go in the order of how much they miss, which is simple to tell and, with
    several features per sensor, takes a whole sensor out at a time.
    """
    order = gaps.mean().sort_values(ascending=False, kind="stable")
    order = list(order[order > 0].index)
    missing = gaps.sum(axis=1).to_numpy()
    best, cut = int((missing == 0).sum()) * gaps.shape[1], 0
    for i, feature in enumerate(order, start=1):
        missing = missing - gaps[feature].to_numpy()
        size = int((missing == 0).sum()) * (gaps.shape[1] - i)
        if size >= best and size > 0:
            best, cut = size, i
    return order[:cut]


def _nothing_left(report: PreparationReport, ctx: AnalysisContext, gaps: pd.DataFrame) -> str:
    """Why there is no row to analyse, and what would help."""
    if not report.n_rows_in:
        return "There are no rows to analyse" + (
            ": label_filter leaves none." if ctx.label_filter is not None else "."
        )
    if report.n_rows_dropped_null_target == report.n_rows_in:
        return f"No row has a value in {ctx.target_col!r}."
    worst = gaps.mean().sort_values(ascending=False)
    worst = _shortened(f"{c} ({f:.0%} missing)" for c, f in worst[worst > 0].items())
    return (
        f"No row is left: each of the {len(gaps)} rows misses a value in some feature, most "
        f"often in {worst}. The null policy was {report.policy.kind!r}; 'auto' keeps more."
    )


def asset_groups(prep: PreparedXY, ctx: AnalysisContext) -> np.ndarray | None:
    """Asset identifier per row of ``prep.X``, or ``None`` if unavailable.

    Used as the ``groups`` argument of a grouped cross-validator so that no
    asset appears in both a training and a test fold.
    """
    if prep.ids is None:
        return None
    col = asset_column(prep.ids.columns, ctx.cfg)
    return None if col is None else prep.ids[col].to_numpy()


def warn_if_events_repeat(ctx: AnalysisContext, what: str) -> None:
    """Say that ``what`` is too confident when events have several rows each (windows)."""
    rows = ctx.rows
    if not rows.independent:
        df = ctx.filtered()
        warnings.warn(
            f"{what} count {df.height} rows as independent, but they come from "
            f"{df[rows.event].n_unique()} events: they look far more certain than they are. "
            "Use one row per event; SeparabilityTest takes windows into account.",
            stacklevel=3,
        )


def rows_over_time(
    ctx: AnalysisContext, channels: list[str] | None = None
) -> tuple[pd.DataFrame, Rows, list[str]]:
    """The table in time order, what its rows are, and its channels.

    For the analyses that follow channels over time. Ids and label columns are never
    channels, whatever their dtype. Rows that are not known to follow each other in
    time are taken in the best order there is, with a warning.
    """
    rows = ctx.rows
    df = ctx.filtered().to_pandas()
    if by := [c for c in (rows.asset, rows.time) if c is not None and rows.time is not None]:
        df = df.sort_values(by).reset_index(drop=True)
    if not rows.over_time:
        warnings.warn(
            "The rows of this table do not follow each other in time, as far as it tells: "
            "there is no time axis. Use a table of windows, or events cut at regular times.",
            stacklevel=3,
        )
    if channels is None:
        skip = {ctx.target_col, rows.time, *id_cols_for(ctx.cfg), *ctx.label_cols}
        channels = [c for c in df.select_dtypes(include="number").columns if c not in skip]
    return df, rows, channels


def gaps_over_time(df: pd.DataFrame, channels: list[str]) -> dict[str, str]:
    """The ``missing_values`` entry of an analysis that skips gaps channel by channel."""
    gaps = int(df[channels].isna().any().sum())
    said = f"skipped, channel by channel; {gaps} of {len(channels)} channels have gaps"
    return {"missing_values": said if gaps else "none"}


@dataclass(frozen=True)
class CVPlan:
    """A cross-validation splitter together with the groups it respects.

    ``scheme`` and ``reason`` are meant to be reported by the analysis, so
    that a reader of the metrics can tell whether they describe performance
    on *unseen assets* or merely on unseen events of known assets.
    """

    cv: Any
    groups: np.ndarray | None
    n_splits: int
    n_groups: int
    scheme: str
    reason: str

    @property
    def grouped(self) -> bool:
        return self.groups is not None

    def split(self, X: np.ndarray, y: np.ndarray):
        return self.cv.split(X, y, groups=self.groups)


def make_cv(
    prep: PreparedXY,
    ctx: AnalysisContext,
    n_splits: int = 5,
    *,
    group_by_asset: bool = True,
    warn_on_ungrouped: bool = True,
) -> CVPlan:
    """Build a fold splitter that keeps whole assets on one side of the split.

    With several events per asset — the norm — a plain
    :class:`~sklearn.model_selection.StratifiedKFold` puts events of the same
    asset in both train and test. The model can then key off asset-specific
    quirks, and the reported metrics describe *unseen events of known assets*
    rather than unseen assets, which is optimistic. Grouping on the asset id
    with :class:`~sklearn.model_selection.StratifiedGroupKFold` removes that
    leak; ``n_splits`` is capped by the number of groups.

    Falls back to ungrouped stratified folds — with a warning — when no asset
    column survived preparation or when every row is the same asset.
    """
    y = prep.y
    if y is None:
        raise ValueError("make_cv needs labels; prepare_xy returned y=None.")
    n_splits = max(int(n_splits), 2)
    min_class = int(np.bincount(y).min()) if len(y) else 0

    groups = asset_groups(prep, ctx) if group_by_asset else None
    n_groups = int(len(np.unique(groups))) if groups is not None else 0

    if groups is not None and n_groups >= 2:
        eff = min(n_splits, n_groups)
        if eff < 2:  # unreachable given n_groups >= 2, kept as a guard
            raise ValueError(f"Cannot build {n_splits}-fold CV over {n_groups} assets.")
        reason = f"folds are disjoint by asset over {n_groups} assets"
        if n_groups == len(y):
            reason += " (one event per asset: grouping is a no-op)"
        return CVPlan(
            cv=StratifiedGroupKFold(n_splits=eff, shuffle=True, random_state=ctx.cfg.random_state),
            groups=groups,
            n_splits=eff,
            n_groups=n_groups,
            scheme="stratified_group_kfold",
            reason=reason,
        )

    if not group_by_asset:
        reason = "grouping disabled by the caller (group_by_asset=False)"
    elif groups is None:
        reason = (
            "no asset column in the prepared frame, so folds may split events "
            "of one asset across train and test; metrics can be optimistic"
        )
    else:
        reason = f"all rows belong to a single asset ({n_groups} group)"
    if warn_on_ungrouped and group_by_asset:
        warnings.warn(f"Ungrouped cross-validation: {reason}.", stacklevel=3)

    eff = min(n_splits, min_class) if min_class else n_splits
    if eff < 2:
        raise ValueError(f"Smallest class has {min_class} rows; need >= 2 for stratified CV.")
    return CVPlan(
        cv=StratifiedKFold(n_splits=eff, shuffle=True, random_state=ctx.cfg.random_state),
        groups=None,
        n_splits=eff,
        n_groups=n_groups,
        scheme="stratified_kfold",
        reason=reason,
    )


class Analysis(Protocol):
    name: str
    requires: tuple[str, ...]
    # "full"  — needs a class label on every analysed row (default),
    # "partial" — works with sparse labels (semi-supervised),
    # "none" — runs without labels (and may compare with them when there are some).
    needs_labels: str
    # "any"         — every table will do (default),
    # "independent" — p-values or intervals count rows: one row per event, or it warns,
    # "over_time"   — follows channels over time: windows, or events at regular times.
    needs_rows: str
    # "complete"   — needs rows without a missing value (default),
    # "keep"       — its model takes missing values as they are,
    # "by_feature" — looks at one feature (or pair) at a time, on the rows that have it.
    nulls: str

    def run(self, ctx: AnalysisContext) -> Any: ...


def _why_not(a: Analysis, ctx: AnalysisContext) -> str | None:
    """What the table lacks for this analysis, or ``None`` when it can run."""
    needs = getattr(a, "needs_labels", "full")
    if needs != "none" and ctx.target_col is None:
        return f"it requires labels (needs_labels={needs!r}) but the context has target_col=None"
    if getattr(a, "needs_rows", "any") == "over_time" and ctx.rows.over_time is False:
        return (
            "it follows channels over time, but this table has one row per event; use windows "
            "(WindowSpec.tumbling), or events cut at regular times"
        )
    return None


def run_analyses(analyses: list[Analysis], ctx: AnalysisContext) -> dict[str, Any]:
    """Topo-sort by `requires` and execute. Stores each result on ctx.results.

    Analyses that the table cannot serve (a supervised one on a context with
    ``target_col=None``, one over time on a table of events) are skipped with a
    warning, along with anything that depends on them. ``ctx.skipped`` has the reasons.
    """
    by_name = {a.name: a for a in analyses}
    ordered: list[Analysis] = []
    seen: set[str] = set()
    in_progress: set[str] = set()

    def visit(name: str) -> None:
        if name in seen:
            return
        if name in in_progress:
            raise ValueError(f"Cyclic analysis dependency at: {name}")
        if name not in by_name:
            raise ValueError(f"Missing required analysis: {name}")
        in_progress.add(name)
        for dep in by_name[name].requires:
            visit(dep)
        in_progress.discard(name)
        seen.add(name)
        ordered.append(by_name[name])

    for a in analyses:
        visit(a.name)

    skipped: set[str] = set()
    for a in ordered:
        dep_skipped = [d for d in a.requires if d in skipped]
        why = f"depends on skipped {dep_skipped}" if dep_skipped else _why_not(a, ctx)
        if why:
            skipped.add(a.name)
            ctx.skipped[a.name] = why
            warnings.warn(f"Skipping analysis '{a.name}': {why}.", stacklevel=2)
            continue
        ctx.skipped.pop(a.name, None)
        ctx.results[a.name] = a.run(ctx)
    return ctx.results
