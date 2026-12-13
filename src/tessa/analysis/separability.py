"""Is class discrimination possible at all? — permutation-tested CV.

Answers the mission's third question with a significance level instead of
a bare accuracy number: a grouped/stratified cross-validated balanced
accuracy is compared against its null distribution obtained by refitting
on label-shuffled data.

Folds are grouped by asset by default, so the observed score describes
discrimination on *unseen assets* (see :func:`tessa.analysis.base.make_cv`).
How the assets fall into folds moves the score by several points, so it is the
mean over ``n_repeats`` ways of splitting them.

**The null** keeps what makes labels easier to guess than it seems. Events of one
asset are alike, and often have the same class: shuffled one by one, their labels
lose that, the null comes out too narrow, and noise passes as separable (in a fifth
to a third of simulated datasets). So labels move between assets as a set:
every asset gets the labels of another one, in random order. Windows of one event
keep a common label for the same reason. With few assets of one class each, hardly
any other assignment exists, and the answer is that nothing can be told.

**Shortcuts.** Classes can be told apart for reasons that have nothing to do with the
signals: events of one class are longer, or lack a sensor. The same test is therefore
run on those facts alone. If one of them does about as well as the features, the
verdict is "undecided".

The permutation loop is written out rather than delegated to
``sklearn.model_selection.permutation_test_score`` because that function
couples two independent choices: passing ``groups`` to it both groups the
folds *and* restricts label shuffling to within each group. Keeping the two
apart lets the folds be asset-disjoint while the null stays the intended one;
``permute_within_assets`` opts into the stricter within-asset null when the data
can support it.

Outputs:
- observed CV balanced accuracy, its range over the repeated splits, and the
  permutation p-value ("probability of scoring this well with meaningless labels"),
- chance level (balanced accuracy of guessing = 1 / n_classes),
- the verdict — "separable", "not separable" or "undecided" — and why,
- what each shortcut scores,
- label-conditioned silhouette on the standardized feature matrix —
  a geometry-based second opinion that doesn't involve a classifier.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Iterator

import numpy as np
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from tessa.analysis.base import (
    AnalysisContext,
    CVPlan,
    PreparedXY,
    asset_column,
    asset_groups,
    make_cv,
    prepare_xy,
    seeded,
)
from tessa.dataset.builder import EVENT_END, EVENT_START

MAX_TREE_ROWS = 2_000
MAX_PAIRED_ROWS = 5_000


def _forest(params: dict, ctx: AnalysisContext, n_rows: int) -> RandomForestClassifier:
    """A forest that stays affordable when it is fitted a thousand times.

    On a large table each tree sees ``MAX_TREE_ROWS`` rows instead of as many as there
    are. Together the trees still see all of them.
    """
    params = seeded(params, ctx.cfg)
    if params.get("bootstrap", True) and params.get("max_samples") is None:
        # The smallest training set has at least half of the rows.
        params["max_samples"] = MAX_TREE_ROWS if n_rows > 2 * MAX_TREE_ROWS else None
    return RandomForestClassifier(**params)


def _cv_balanced_accuracy(model: Any, X: np.ndarray, y: np.ndarray, plan: CVPlan) -> float:
    """Mean balanced accuracy over ``plan``'s folds, refitting each time."""
    scores = []
    for tr, te in plan.split(X, y):
        est = clone(model)
        est.fit(X[tr], y[tr])
        scores.append(balanced_accuracy_score(y[te], est.predict(X[te])))
    return float(np.mean(scores)) if scores else float("nan")


def _shared_events(prep: PreparedXY, ctx: AnalysisContext) -> np.ndarray | None:
    """The event of every row when events have several rows, each with one class."""
    rows = ctx.rows
    if rows.independent:
        return None
    events = prep.ids[rows.event]
    if (pd.Series(prep.y).groupby(events.to_numpy()).nunique() > 1).any():
        warnings.warn(
            "Some events carry more than one class, so labels are shuffled row by row. "
            "Rows of one event are not independent: the p-value is too small.",
            stacklevel=3,
        )
        return None
    return events.to_numpy()


def _shuffle(
    y: np.ndarray,
    groups: np.ndarray | None,
    rng,
    events: np.ndarray | None = None,
    assets: np.ndarray | None = None,
) -> np.ndarray:
    """Labels that say nothing about the signals.

    Permutes ``y`` within each group when ``groups`` is given, between ``assets`` when
    those are (see :func:`_exchange`), and globally otherwise. With ``events``, the rows
    of one event keep a common label.
    """
    if events is not None:
        _, first, event_of_row = np.unique(events, return_index=True, return_inverse=True)
        by_event = [None if ids is None else ids[first] for ids in (groups, assets)]
        return _shuffle(y[first], by_event[0], rng, assets=by_event[1])[event_of_row]
    if groups is not None:
        out = np.empty_like(y)
        out[np.argsort(groups, kind="stable")] = y[_mixed_within(groups, rng)]
        return out
    if assets is not None:
        return _exchange(y, assets, rng)
    return y[rng.permutation(len(y))]


def _mixed_within(groups: np.ndarray, rng) -> np.ndarray:
    """The rows sorted by group, in random order within each."""
    return np.lexsort((rng.random_sample(len(groups)), groups))


def _exchange(y: np.ndarray, assets: np.ndarray, rng) -> np.ndarray:
    """Every asset gets the labels of another one, in random order.

    An asset with more events than the other repeats them, one with fewer leaves some
    out. Assets stay as mixed, or as pure, as they were.
    """
    _, asset, size = np.unique(assets, return_inverse=True, return_counts=True)
    start = np.cumsum(size) - size
    place = np.empty(len(y), dtype=int)  # of a row among those of its asset
    place[np.argsort(asset, kind="stable")] = np.arange(len(y)) - np.repeat(start, size)
    n_classes = len(np.unique(y))
    for _ in range(20):
        other = rng.permutation(len(size))[asset]
        out = y[_mixed_within(asset, rng)[start[other] + place % size[other]]]
        if len(np.unique(out)) == n_classes:  # a rare class can be left out
            return out
    return y[rng.permutation(len(y))]


def _same_classes(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two labellings are the same but for the names of the classes."""
    pairs = np.count_nonzero(np.bincount(a * (b.max() + 1) + b))
    return pairs == len(np.unique(a)) == len(np.unique(b))


def _repeated(plan: CVPlan, n_repeats: int, seed: int) -> list[CVPlan]:
    """``plan``, and more of its kind that put the assets into other folds."""
    if plan.grouped and plan.n_groups <= plan.n_splits:
        return [plan]  # every asset is a fold of its own, always
    kind = type(plan.cv)
    return [plan] + [
        replace(plan, cv=kind(n_splits=plan.n_splits, shuffle=True, random_state=seed + r))
        for r in range(1, max(n_repeats, 1))
    ]


# A shortcut that gets this far from guessing to the score of the features explains it.
_AS_GOOD = 0.9
# Shuffles of the labels alone, to see how often they come out as they were.
_LABEL_DRAWS = 500
# Not a flaw by itself: a fault comes late in the life of a machine.
_START_TIME = "start time"


def _shortcuts(prep: PreparedXY, ctx: AnalysisContext) -> dict[str, np.ndarray]:
    """What could tell the classes apart without the signals, as features of their own."""
    df = ctx.filtered()
    rows = ctx.rows
    found: dict[str, np.ndarray] = {}
    if rows.independent and {EVENT_START, EVENT_END} <= set(df.columns):
        times = df.select(
            length=(pl.col(EVENT_END) - pl.col(EVENT_START)).dt.total_seconds(),
            start=pl.col(EVENT_START).dt.epoch("s"),
            since_first=(
                pl.col(EVENT_START) - pl.col(EVENT_START).min().over(rows.asset or pl.lit(0))
            ).dt.total_seconds(),
        ).to_numpy()[prep.row_index]
        found = {"event length": times[:, :1], _START_TIME: times[:, 1:]}
    gaps = [c for c in prep.report.feature_null_fracs if c in prep.feature_cols]
    if gaps:
        missing = df.select(pl.col(gaps).is_null() | pl.col(gaps).cast(pl.Float64).is_nan())
        missing = missing.to_numpy()[prep.row_index]
        # One column per sensor is enough, and its features share their gaps.
        patterns = {column.tobytes(): column for column in missing.T}
        found["which values are missing"] = np.stack(list(patterns.values()), axis=1).astype(float)
    return {k: v.astype(float) for k, v in found.items() if (np.ptp(v, axis=0) > 0).any()}


def holdout_test(
    ctx: AnalysisContext,
    holdout: pl.DataFrame,
    n_permutations: int = 1000,
    rf_params: dict | None = None,
) -> dict[str, Any]:
    """Fit on every row of ``ctx``, then score once on ``holdout``.

    This asks whether what was learned carries over to rows that were never
    explored. Cross-validating *within* the held-out rows does not: it refits on
    them, so it can pass even when the classes look the opposite way round there.

    The p-value shuffles the held-out labels against the fixed predictions as
    :class:`SeparabilityTest` does: between assets, and one label per event, so that
    several windows of one event count as one observation.

    Raises
    ------
    ValueError
        If ``holdout`` lacks a feature the model was fitted on, or has fewer than
        two classes among the rows that can be scored.
    """
    prep = prepare_xy(ctx, nulls=SeparabilityTest.nulls)
    missing = [c for c in prep.feature_cols if c not in holdout.columns]
    if missing:
        raise ValueError(f"The holdout table lacks feature column(s) {missing}.")

    df = holdout.to_pandas()
    known = df[ctx.target_col].isin(prep.encoder.classes_)
    present = df[prep.feature_cols].notna()
    # Gaps are as welcome as they were in the rows that the model learns from.
    keeps_gaps = prep.report.policy.kind in ("auto", "keep")
    df = df[known & (present.any(axis=1) if keeps_gaps else present.all(axis=1))]
    y = prep.encoder.transform(df[ctx.target_col])
    n_classes = len(np.unique(y))
    if n_classes < 2:
        raise ValueError(
            f"Only {len(df)} of {holdout.height} holdout rows can be scored, covering "
            f"{n_classes} class(es); at least 2 classes are needed."
        )

    params = rf_params or SeparabilityTest().rf_params
    model = _forest(params, ctx, len(prep.X))
    model.fit(prep.X.to_numpy(dtype=float), prep.y)
    predicted = model.predict(df[prep.feature_cols].to_numpy(dtype=float))
    observed = balanced_accuracy_score(y, predicted)

    events = df["event_id"].to_numpy() if "event_id" in df.columns else np.arange(len(df))
    asset_col = asset_column(df.columns, ctx.cfg)
    assets = None if asset_col is None else df[asset_col].to_numpy()
    rng = np.random.RandomState(ctx.cfg.random_state)
    null = np.array(
        [
            balanced_accuracy_score(_shuffle(y, None, rng, events, assets), predicted)
            for _ in range(n_permutations)
        ]
    )
    p_value = float((np.sum(null >= observed) + 1.0) / (n_permutations + 1))
    chance = 1.0 / n_classes
    return {
        "balanced_accuracy": float(observed),
        "chance_level": chance,
        "perm_p_value": p_value,
        "verdict": "confirmed" if p_value <= 0.05 and observed > chance else "not confirmed",
        "n_training_rows": len(prep.X),
        "n_events_scored": len(np.unique(events)),
        "n_rows_skipped": holdout.height - len(df),
        "n_features": len(prep.feature_cols),
    }


@dataclass
class SeparabilityTest:
    """Are the classes distinguishable on assets that the model has not seen?

    Parameters
    ----------
    n_splits : int
        Folds of the cross-validation; as many as there are assets at most.
    n_permutations : int
        How often the labels are shuffled for the p-value.
    n_repeats : int
        Ways of splitting the assets into folds that the accuracy is averaged over.
    group_by_asset : bool
        Keep all events of an asset in one fold.
    permute_within_assets : bool
        Shuffle the labels only within each asset. Stricter, and needs assets that have
        events of several classes.

    The ``summary`` holds the accuracy, the p-value and the ``verdict`` with its reason
    (``why``). "undecided" means that the classes differ, but a shortcut does about as
    well as the features, or that the data could not have shown a difference. The table
    ``shortcuts`` has what each shortcut scores by itself.
    """

    name: str = "separability"
    requires: tuple[str, ...] = ()
    needs_labels: str = "full"
    nulls: str = "keep"
    n_splits: int = 5
    n_permutations: int = 200
    n_repeats: int = 10
    group_by_asset: bool = True
    permute_within_assets: bool = False
    rf_params: dict = field(
        default_factory=lambda: dict(n_estimators=200, max_depth=None, n_jobs=-1, random_state=None)
    )

    def run(self, ctx: AnalysisContext) -> dict[str, Any]:
        prep = prepare_xy(ctx, nulls=self.nulls)
        X, y = prep.X.to_numpy(dtype=float), prep.y
        n_classes = len(prep.class_names)
        if n_classes < 2:
            raise ValueError("Separability needs at least 2 classes.")

        plan = make_cv(prep, ctx, self.n_splits, group_by_asset=self.group_by_asset)
        plans = _repeated(plan, self.n_repeats, ctx.cfg.random_state)

        assets = asset_groups(prep, ctx)
        if assets is not None:
            assets = np.unique(assets, return_inverse=True)[1]
        within = assets if self.permute_within_assets else None
        if within is not None:
            informative = sum(len(np.unique(y[within == g])) > 1 for g in np.unique(within))
            if informative < 2:
                warnings.warn(
                    f"permute_within_assets=True but only {informative} asset(s) "
                    "carry more than one class; within-asset shuffling would be "
                    "near-degenerate. Falling back to shuffling between assets.",
                    stacklevel=2,
                )
                within = None
        rng = np.random.RandomState(ctx.cfg.random_state)
        events = _shared_events(prep, ctx)
        shortcuts = _shortcuts(prep, ctx)

        # The permutations fill the cores, so each forest gets one.
        model = _forest(self.rf_params, ctx, len(X)).set_params(n_jobs=1)

        def jobs() -> Iterator[tuple[np.ndarray, np.ndarray, CVPlan]]:
            yield from ((X, y, p) for p in plans)
            # The shuffled labels are scored on one split each. That they vary a little
            # more than the mean over several splits only makes the p-value cautious.
            for _ in range(self.n_permutations):
                yield X, _shuffle(y, within, rng, events, assets), plan
            yield from ((facts, y, p) for facts in shortcuts.values() for p in plans)

        scores = np.asarray(
            Parallel(n_jobs=-1)(delayed(_cv_balanced_accuracy)(model, *job) for job in jobs()),
            dtype=float,
        )
        own, perm_scores, rest = np.split(scores, [len(plans), len(plans) + self.n_permutations])
        observed = float(own.mean())
        # sklearn's convention: the observed score counts as one draw, so the
        # p-value can never be exactly 0.
        p_value = float((np.sum(perm_scores >= observed) + 1.0) / (self.n_permutations + 1))

        chance = 1.0 / n_classes  # balanced accuracy of uninformed guessing
        beyond_chance = float(np.quantile(perm_scores, 0.95)) if len(perm_scores) else chance
        by_shortcut = pd.DataFrame(
            {
                "shortcut": list(shortcuts),
                "cv_balanced_accuracy": rest.reshape(len(shortcuts), len(plans)).mean(axis=1),
            }
        )
        by_shortcut["beyond_chance"] = by_shortcut["cv_balanced_accuracy"] > beyond_chance

        # Shuffling can return the labels as they were, the more easily the fewer assets
        # there are. No p-value can be smaller than that. Counting it takes no model.
        n_assets = plan.n_groups if assets is None else int(assets.max()) + 1
        unchanged = 0.0
        if n_assets <= 20 or within is not None:  # with n assets, at most 1 in n
            more = (_shuffle(y, within, rng, events, assets) for _ in range(_LABEL_DRAWS))
            unchanged = sum(_same_classes(y, labels) for labels in more) / _LABEL_DRAWS
        verdict, why = _verdict(
            observed, chance, p_value, self.n_permutations, unchanged, by_shortcut, n_assets
        )
        summary = pd.DataFrame(
            [
                {
                    "cv_balanced_accuracy": observed,
                    "lowest_split": float(own.min()),
                    "highest_split": float(own.max()),
                    "chance_level": chance,
                    "perm_p_value": p_value,
                    "n_permutations": self.n_permutations,
                    "n_splits": plan.n_splits,
                    "n_repeats": len(plans),
                    "silhouette_labels": _silhouette(prep, ctx),
                    "verdict": verdict,
                    "why": why,
                    "cv_scheme": plan.scheme,
                    "n_assets": plan.n_groups,
                    "permutation_null": "within_asset"
                    if within is not None
                    else "events"
                    if assets is None
                    else "between_assets",
                }
            ]
        )

        return {
            "summary": summary,
            "shortcuts": by_shortcut,
            "perm_scores": perm_scores,
            "verdict": verdict,
            "why": why,
            "class_names": prep.class_names,
            "cv_scheme": plan.scheme,
            "cv_grouped": plan.grouped,
            "cv_reason": plan.reason,
            **prep.report.as_result(),
        }


def _verdict(
    observed: float,
    chance: float,
    p_value: float,
    n_permutations: int,
    unchanged: float,
    shortcuts: pd.DataFrame,
    n_assets: int,
) -> tuple[str, str]:
    """``(verdict, why)`` from the scores.

    ``unchanged`` is the share of shuffles that leave the classes as they are.
    """
    if unchanged > 0.05:
        return "undecided", (
            f"there are too few assets ({n_assets}): a shuffle gives them the labels they have "
            f"in {unchanged:.0%} of cases, so not even a perfect score would be significant"
        )
    if 1 / (n_permutations + 1) > 0.05:
        return "undecided", "there are too few permutations for a p-value below 0.05"
    if not (p_value <= 0.05 and observed > chance):
        return "not separable", f"shuffled labels score as well in {p_value:.0%} of cases"
    told = shortcuts[shortcuts["beyond_chance"]]
    as_good = told["cv_balanced_accuracy"] - chance >= _AS_GOOD * (observed - chance)
    others = told["shortcut"] != _START_TIME
    why = f"the features score {observed:.2f}, guessing {chance:.2f}"
    for row in told.itertuples():
        why += f"; {row.shortcut} alone scores {row.cv_balanced_accuracy:.2f}"
    if (as_good & others).any():
        return "undecided", why + ". That could be all that the features show"
    if others.any():
        why += ". Part of the difference may not be in the signals"
    if as_good.any():
        why += ". The classes come from different times: rule out a slow drift"
    return "separable", why


def _silhouette(prep: PreparedXY, ctx: AnalysisContext) -> float:
    """How far apart the classes lie, on complete rows."""
    if prep.X.isna().any(axis=None):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prep = prepare_xy(ctx)
        except ValueError:
            return float("nan")
    n_classes = len(np.unique(prep.y))
    if n_classes < 2 or len(prep.X) <= n_classes:
        return float("nan")
    Z = StandardScaler().fit_transform(prep.X)
    # It compares every row with every other one.
    sample = np.random.default_rng(ctx.cfg.random_state).permutation(len(Z))[:MAX_PAIRED_ROWS]
    if len(np.unique(prep.y[sample])) < 2:
        return float("nan")
    return float(silhouette_score(Z[sample], prep.y[sample]))
