"""Is class discrimination possible at all? — permutation-tested CV.

Answers the mission's third question with a significance level instead of
a bare accuracy number: a grouped/stratified cross-validated balanced
accuracy is compared against its null distribution obtained by refitting
on label-shuffled data.

Folds are grouped by asset by default, so the observed score describes
discrimination on *unseen assets* (see :func:`tessa.analysis.base.make_cv`).

The permutation loop is written out rather than delegated to
``sklearn.model_selection.permutation_test_score`` because that function
couples two independent choices: passing ``groups`` to it both groups the
folds *and* restricts label shuffling to within each group. With one event
per asset — common here — within-group shuffling is a no-op, every
permutation reproduces the observed score and the p-value degenerates to
1.0. Keeping the two apart lets the folds be asset-disjoint while the null
stays the intended one; ``permute_within_assets`` opts into the stricter
within-asset null when the data can support it.

On a table of windows, labels are shuffled one per event, as they were given.
Windows of one event are alike whatever its class, so shuffling them one by one
gives a null that is far too narrow: random labels then pass as separable.

Outputs:
- observed CV balanced accuracy and the permutation p-value
  ("probability of scoring this well with meaningless labels"),
- chance level (balanced accuracy of guessing = 1 / n_classes),
- label-conditioned silhouette on the standardized feature matrix —
  a geometry-based second opinion that doesn't involve a classifier.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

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
    make_cv,
    prepare_xy,
    seeded,
)


def _cv_balanced_accuracy(model: Any, X: np.ndarray, y: np.ndarray, plan: CVPlan) -> float:
    """Mean balanced accuracy over ``plan``'s folds, refitting each time."""
    scores = []
    for tr, te in plan.split(X, y):
        est = clone(model)
        est.fit(X[tr], y[tr])
        scores.append(balanced_accuracy_score(y[te], est.predict(X[te])))
    return float(np.mean(scores)) if scores else float("nan")


def _shared_events(prep: PreparedXY) -> np.ndarray | None:
    """The event of every row when events have several rows, each with one class."""
    if prep.ids is None or "event_id" not in prep.ids.columns:
        return None
    events = prep.ids["event_id"]
    if events.is_unique:
        return None
    if (pd.Series(prep.y).groupby(events.to_numpy()).nunique() > 1).any():
        warnings.warn(
            "Some events carry more than one class, so labels are shuffled row by row. "
            "Rows of one event are not independent: the p-value is too small.",
            stacklevel=3,
        )
        return None
    return events.to_numpy()


def _shuffle(
    y: np.ndarray, groups: np.ndarray | None, rng, events: np.ndarray | None = None
) -> np.ndarray:
    """Permute ``y`` globally, or within each group when ``groups`` is given.

    With ``events``, the rows of one event keep a common label.
    """
    if events is not None:
        _, first, event_of_row = np.unique(events, return_index=True, return_inverse=True)
        by_event = None if groups is None else groups[first]
        return _shuffle(y[first], by_event, rng)[event_of_row]
    if groups is None:
        return y[rng.permutation(len(y))]
    idx = np.arange(len(y))
    for g in np.unique(groups):
        m = groups == g
        idx[m] = rng.permutation(idx[m])
    return y[idx]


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

    The p-value shuffles the held-out labels against the fixed predictions, one
    label per event, so several windows of one event count as one observation.

    Raises
    ------
    ValueError
        If ``holdout`` lacks a feature the model was fitted on, or has fewer than
        two classes among the rows that can be scored.
    """
    prep = prepare_xy(ctx)
    missing = [c for c in prep.feature_cols if c not in holdout.columns]
    if missing:
        raise ValueError(f"The holdout table lacks feature column(s) {missing}.")

    df = holdout.to_pandas()
    known = df[ctx.target_col].isin(prep.encoder.classes_)
    df = df[known & df[prep.feature_cols].notna().all(axis=1)]
    y = prep.encoder.transform(df[ctx.target_col])
    n_classes = len(np.unique(y))
    if n_classes < 2:
        raise ValueError(
            f"Only {len(df)} of {holdout.height} holdout rows can be scored, covering "
            f"{n_classes} class(es); at least 2 classes are needed."
        )

    params = rf_params or SeparabilityTest().rf_params
    model = RandomForestClassifier(**seeded(params, ctx.cfg))
    model.fit(prep.X.to_numpy(dtype=float), prep.y)
    predicted = model.predict(df[prep.feature_cols].to_numpy(dtype=float))
    observed = balanced_accuracy_score(y, predicted)

    events = df["event_id"].to_numpy() if "event_id" in df.columns else np.arange(len(df))
    _, first, event_of_row = np.unique(events, return_index=True, return_inverse=True)
    event_labels = y[first]
    rng = np.random.RandomState(ctx.cfg.random_state)
    null = np.array(
        [
            balanced_accuracy_score(y_null, predicted)
            for y_null in (
                rng.permutation(event_labels)[event_of_row] for _ in range(n_permutations)
            )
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
        "n_events_scored": len(first),
        "n_rows_skipped": holdout.height - len(df),
        "n_features": len(prep.feature_cols),
    }


@dataclass
class SeparabilityTest:
    name: str = "separability"
    requires: tuple[str, ...] = ()
    needs_labels: str = "full"
    n_splits: int = 5
    n_permutations: int = 200
    group_by_asset: bool = True
    permute_within_assets: bool = False
    rf_params: dict = field(
        default_factory=lambda: dict(n_estimators=200, max_depth=None, n_jobs=-1, random_state=None)
    )

    def run(self, ctx: AnalysisContext) -> dict[str, Any]:
        prep = prepare_xy(ctx)
        X, y = prep.X.to_numpy(dtype=float), prep.y
        n_classes = len(prep.class_names)
        if n_classes < 2:
            raise ValueError("Separability needs at least 2 classes.")

        plan = make_cv(prep, ctx, self.n_splits, group_by_asset=self.group_by_asset)
        n_splits = plan.n_splits

        # Which null to test against: global label exchangeability (default),
        # or exchangeability within an asset, which additionally controls for
        # asset identity as a confounder but needs assets that carry >1 label.
        perm_groups = plan.groups if self.permute_within_assets else None
        if perm_groups is not None:
            informative = sum(
                len(np.unique(y[perm_groups == g])) > 1 for g in np.unique(perm_groups)
            )
            if informative < 2:
                warnings.warn(
                    f"permute_within_assets=True but only {informative} asset(s) "
                    "carry more than one class; within-asset shuffling would be "
                    "near-degenerate. Falling back to global permutation.",
                    stacklevel=2,
                )
                perm_groups = None

        model = RandomForestClassifier(**seeded(self.rf_params, ctx.cfg))
        observed = _cv_balanced_accuracy(model, X, y, plan)
        # The permutations already fill the cores; a forest that asks for all of
        # them again in each worker only slows the test down.
        model.set_params(n_jobs=1)
        rng = np.random.RandomState(ctx.cfg.random_state)
        events = _shared_events(prep)
        perm_scores = np.asarray(
            Parallel(n_jobs=-1)(
                delayed(_cv_balanced_accuracy)(
                    model, X, _shuffle(y, perm_groups, rng, events), plan
                )
                for _ in range(self.n_permutations)
            ),
            dtype=float,
        )
        # sklearn's convention: the observed score counts as one draw, so the
        # p-value can never be exactly 0.
        p_value = float((np.sum(perm_scores >= observed) + 1.0) / (self.n_permutations + 1))

        Z = StandardScaler().fit_transform(X)
        sil = (
            float(silhouette_score(Z, y))
            if len(np.unique(y)) > 1 and len(Z) > n_classes
            else float("nan")
        )

        chance = 1.0 / n_classes  # balanced accuracy of uninformed guessing
        verdict = "separable" if p_value <= 0.05 and observed > chance else "not separable"
        summary = pd.DataFrame(
            [
                {
                    "cv_balanced_accuracy": float(observed),
                    "chance_level": chance,
                    "perm_p_value": float(p_value),
                    "n_permutations": self.n_permutations,
                    "n_splits": n_splits,
                    "silhouette_labels": sil,
                    "verdict": verdict,
                    "cv_scheme": plan.scheme,
                    "n_assets": plan.n_groups,
                    "permutation_null": ("within_asset" if perm_groups is not None else "global"),
                }
            ]
        )

        return {
            "summary": summary,
            "perm_scores": perm_scores,
            "class_names": prep.class_names,
            "cv_scheme": plan.scheme,
            "cv_grouped": plan.grouped,
            "cv_reason": plan.reason,
        }
