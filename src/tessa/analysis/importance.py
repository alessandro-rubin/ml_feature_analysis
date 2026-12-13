"""Feature importance analysis (RF MDI + permutation + statistical tests)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance

from tessa.analysis.base import AnalysisContext, prepare_xy, seeded


def _on_own_rows(measure, X: pd.DataFrame, y: np.ndarray, width: int) -> np.ndarray:
    """``measure`` for features with gaps: each on the rows that have it.

    ``measure(X, y)`` gives ``width`` numbers per feature. They are NaN for a feature
    that fewer than two classes have at least twice.
    """
    out = np.full((width, X.shape[1]), np.nan)
    for j, feature in enumerate(X.columns):
        known = X[feature].notna().to_numpy()
        counts = np.bincount(y[known], minlength=1)
        known = known & np.isin(y, np.flatnonzero(counts >= 2))
        if (counts >= 2).sum() >= 2:
            out[:, j] = np.ravel(measure(X.loc[known, [feature]], y[known]))
    return out


@dataclass
class FeatureImportance:
    """Rank the features by several measures at once.

    With missing values, the forest takes them as they are, and the tests of single
    features use the rows that have the feature (``n_rows``). A feature that few rows
    have therefore ranks lower: there is less evidence for it.
    """

    name: str = "importance"
    requires: tuple[str, ...] = ()
    nulls: str = "keep"
    rf_params: dict = field(
        default_factory=lambda: dict(n_estimators=300, max_depth=None, n_jobs=-1, random_state=None)
    )
    permutation_repeats: int = 10

    def run(self, ctx: AnalysisContext) -> dict[str, Any]:
        prep = prepare_xy(ctx, nulls=self.nulls)
        X, y = prep.X, prep.y
        gaps = bool(X.isna().any(axis=None))

        rf = RandomForestClassifier(**seeded(self.rf_params, ctx.cfg))
        rf.fit(X, y)
        mdi = pd.Series(rf.feature_importances_, index=prep.feature_cols, name="rf_mdi")

        # One level of parallelism: the features are shuffled in parallel below.
        forest_jobs = rf.n_jobs
        rf.set_params(n_jobs=1)
        perm = permutation_importance(
            rf,
            X,
            y,
            n_repeats=self.permutation_repeats,
            random_state=ctx.cfg.random_state,
            n_jobs=-1,
        )
        rf.set_params(n_jobs=forest_jobs)
        perm_mean = pd.Series(perm.importances_mean, index=prep.feature_cols, name="perm_mean")
        perm_std = pd.Series(perm.importances_std, index=prep.feature_cols, name="perm_std")

        # Constant features (common in real exports: a counter that never
        # moves) get NaN statistics, which rank last below. Silence the
        # warnings they raise; a feature constant *within* each class gets an
        # infinite F, which ranks first, as it should.
        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            warnings.filterwarnings("ignore", message="Features .* are constant")
            f_scores, f_pvals = _on_own_rows(f_classif, X, y, 2) if gaps else f_classif(X, y)
            anova = pd.DataFrame(
                {"anova_f": f_scores, "anova_p": f_pvals},
                index=prep.feature_cols,
            )

            kw_rows = []
            for col in prep.feature_cols:
                if X[col].nunique() <= 1:
                    # All ties: scipy divides by a zero tie correction and
                    # returns an infinite H, which would rank the feature first.
                    stat, pval = np.nan, np.nan
                else:
                    groups = [X.loc[y == c, col].dropna().to_numpy() for c in np.unique(y)]
                    groups = [g for g in groups if len(g)]
                    stat, pval = kruskal(*groups) if len(groups) > 1 else (np.nan, np.nan)
                kw_rows.append({"feature": col, "kw_stat": stat, "kw_p": pval})
            kw = pd.DataFrame(kw_rows).set_index("feature")

        mutual_info = partial(mutual_info_classif, random_state=ctx.cfg.random_state)
        mi = _on_own_rows(mutual_info, X, y, 1)[0] if gaps else mutual_info(X, y)
        mi = pd.Series(mi, index=prep.feature_cols, name="mutual_info")

        n_rows = X.notna().sum().rename("n_rows")
        results = pd.concat([mdi, perm_mean, perm_std, anova, kw, mi, n_rows], axis=1)
        # Rank-based aggregation: per-method ranks are scale-free, so one
        # feature with a huge unbounded F statistic cannot dominate the blend
        # the way min-max normalization lets it.
        method_cols = ["rf_mdi", "perm_mean", "anova_f", "kw_stat", "mutual_info"]
        ranks = results[method_cols].rank(ascending=False, na_option="bottom")
        results["mean_rank"] = ranks.mean(axis=1)
        n = len(results)
        results["score_composite"] = 1.0 - (results["mean_rank"] - 1.0) / max(n - 1, 1)
        results = results.sort_values("mean_rank", ascending=True)
        results.insert(0, "rank", range(1, len(results) + 1))

        return {
            "table": results,
            "model": rf,
            "class_names": prep.class_names,
            **prep.report.as_result(),
        }
