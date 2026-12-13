"""Analysis protocol, context, and DAG runner."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Protocol

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from tessa.config import Config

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


@dataclass(frozen=True)
class NullPolicy:
    """How :func:`prepare_xy` handles nulls in the feature matrix.

    kind:
      - ``"drop_rows"`` — drop any row with a null feature (legacy
        behaviour, now reported and warned about).
      - ``"drop_features"`` — drop features whose null fraction exceeds
        ``max_feature_null_frac``, then drop remaining null rows.
      - ``"impute_median"`` — drop all-null features, fill remaining
        nulls with the per-feature median.

    Under every kind, feature columns that are null on *every* row are
    dropped first (with a :class:`UserWarning`): they carry no information,
    and under ``"drop_rows"`` a single one would otherwise discard every row.

    Rows with a null *target* are always dropped (and counted).
    """

    kind: Literal["drop_rows", "drop_features", "impute_median"] = "drop_rows"
    max_feature_null_frac: float = 0.5
    warn_row_drop_frac: float = 0.2


@dataclass(frozen=True)
class PreparationReport:
    """What :func:`prepare_xy` did to the data — never silent."""

    policy: NullPolicy
    n_rows_in: int
    n_rows_out: int
    n_rows_dropped_null_target: int
    n_rows_dropped_null_features: int
    dropped_features: dict[str, float]  # name -> null fraction
    imputed_features: dict[str, float]  # name -> null fraction imputed
    feature_null_fracs: dict[str, float]  # offenders only (frac > 0)

    def summary(self) -> str:
        lines = [
            f"prepare_xy [{self.policy.kind}]: "
            f"{self.n_rows_in} rows in -> {self.n_rows_out} out "
            f"({self.n_rows_dropped_null_target} null-target, "
            f"{self.n_rows_dropped_null_features} null-feature rows dropped)"
        ]
        if self.dropped_features:
            lines.append(
                "dropped features: "
                + ", ".join(f"{k} ({v:.0%} null)" for k, v in self.dropped_features.items())
            )
        if self.imputed_features:
            lines.append(
                "imputed features: "
                + ", ".join(f"{k} ({v:.0%} null)" for k, v in self.imputed_features.items())
            )
        return "\n".join(lines)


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
    `null_policy` governs null handling at the sklearn boundary.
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
) -> PreparedXY:
    """Filter, handle nulls per policy, split into numeric X and encoded y.

    With ``ctx.target_col is None`` (or ``ignore_target=True``) no label is
    required: ``y``/``encoder`` come back ``None``, no rows are dropped for
    null targets, and the target column (if present) is still excluded
    from the features.

    Results are cached on the context (keyed by ``drop_cols``, policy and
    target handling) so chained analyses share one preparation instead of
    redoing the polars -> pandas conversion and null handling each time.
    """
    pol = policy or ctx.null_policy
    use_target = ctx.target_col is not None and not ignore_target
    cache_key = (tuple(sorted(drop_cols)), pol, use_target)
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

    if pol.kind == "drop_features":
        too_sparse = {
            c: f
            for c, f in offenders.items()
            if c not in all_null and f > pol.max_feature_null_frac
        }
        X = X.drop(columns=list(too_sparse))
        dropped_features.update(too_sparse)
    elif pol.kind == "impute_median":
        to_impute = {c: f for c, f in offenders.items() if c not in dropped_features}
        if to_impute:
            X = X.fillna(X.median(numeric_only=True))
            imputed_features = to_impute

    row_mask = X.notna().all(axis=1)
    n_null_rows = int((~row_mask).sum())
    X = X[row_mask]
    row_index = X.index.to_numpy()
    X = X.reset_index(drop=True)
    if y_raw is not None:
        y_raw = y_raw[row_mask].reset_index(drop=True)
    if ids is not None:
        ids = ids[row_mask].reset_index(drop=True)

    report = PreparationReport(
        policy=pol,
        n_rows_in=n_in,
        n_rows_out=len(X),
        n_rows_dropped_null_target=n_null_target,
        n_rows_dropped_null_features=n_null_rows,
        dropped_features=dropped_features,
        imputed_features=imputed_features,
        feature_null_fracs=offenders,
    )
    if n_in > 0 and (n_in - len(X)) / n_in > pol.warn_row_drop_frac:
        warnings.warn(
            f"prepare_xy dropped {n_in - len(X)}/{n_in} rows "
            f"({(n_in - len(X)) / n_in:.0%}). {report.summary()}",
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
