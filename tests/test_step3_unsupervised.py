"""Step-3: optional-label context, anomaly ensemble, separability test."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from tessa.analysis import (
    AnalysisContext,
    AnomalyDetection,
    DistributionAnalysis,
    FeatureImportance,
    PairwiseSeparability,
    SeparabilityTest,
    prepare_xy,
    run_analyses,
)
from tessa.analysis.separability import _shuffle
from tessa.config import Config
from tessa.results import ResultStore
from tessa.results.figures import figures_for_run
from tessa.run import _ANALYSES, Run


def _unlabeled_df(n: int = 200, n_outliers: int = 8, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(5, 2, n)
    f3 = rng.normal(-3, 0.5, n)
    # inject outliers into f2 only, on the last rows
    f2[-n_outliers:] += 25.0
    return pl.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(n)],
            "asset_id": [f"A{i % 4}" for i in range(n)],
            "f1": f1,
            "f2": f2,
            "f3": f3,
        }
    )


def _labeled_df(n_per_class: int = 40, separable: bool = True, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for cls, shift in (("healthy", 0.0), ("fault", 3.0 if separable else 0.0)):
        for _ in range(n_per_class):
            rows.append(
                {
                    "class": cls,
                    "f_a": float(rng.normal(shift, 1.0)),
                    "f_b": float(rng.normal(0, 1.0)),
                }
            )
    return pl.DataFrame(rows)


# ── optional-label context ──────────────────────────────────────────────────


def test_prepare_xy_without_target():
    ctx = AnalysisContext(df=_unlabeled_df(), cfg=Config())
    prep = prepare_xy(ctx)
    assert prep.y is None and prep.encoder is None
    assert prep.class_names == []
    assert prep.feature_cols == ["f1", "f2", "f3"]
    assert list(prep.ids.columns) == ["event_id", "asset_id"]


def test_runner_skips_supervised_without_labels():
    ctx = AnalysisContext(df=_unlabeled_df(), cfg=Config())
    analyses = [
        FeatureImportance(rf_params={"n_estimators": 10, "n_jobs": 1}),
        AnomalyDetection(
            run_lof=False, run_mahalanobis=False, iforest_params={"n_estimators": 50, "n_jobs": 1}
        ),
    ]
    with pytest.warns(UserWarning, match="requires labels"):
        results = run_analyses(analyses, ctx)
    assert "importance" not in results
    assert "anomaly" in results


def test_runner_skips_dependents_of_skipped():
    class Downstream:
        name = "downstream"
        requires = ("importance",)
        needs_labels = "none"

        def run(self, ctx):
            return "ran"

    ctx = AnalysisContext(df=_unlabeled_df(), cfg=Config())
    with pytest.warns(UserWarning):
        results = run_analyses(
            [FeatureImportance(rf_params={"n_estimators": 10}), Downstream()], ctx
        )
    assert "downstream" not in results


# ── anomaly ensemble ────────────────────────────────────────────────────────


def test_anomaly_finds_injected_outliers():
    n, n_out = 200, 8
    ctx = AnalysisContext(df=_unlabeled_df(n, n_out), cfg=Config())
    out = AnomalyDetection(
        contamination=0.05,
        iforest_params={"n_estimators": 100, "n_jobs": 1},
    ).run(ctx)

    scores = out["scores"]
    assert {"iforest", "lof", "mahalanobis", "ensemble"} <= set(scores.columns)
    top = scores.nlargest(n_out, "ensemble")["event_id"].tolist()
    expected = {f"e{i}" for i in range(n - n_out, n)}
    # at least 6 of the 8 injected outliers in the top-8
    assert len(expected & set(top)) >= 6


def test_anomaly_attribution_points_at_perturbed_feature():
    n, n_out = 200, 8
    ctx = AnalysisContext(df=_unlabeled_df(n, n_out), cfg=Config())
    out = AnomalyDetection(iforest_params={"n_estimators": 100, "n_jobs": 1}).run(ctx)
    for row in out["top_contributors"][-n_out:]:
        assert row[0][0] == "f2"  # the feature we shifted by +25


def test_anomaly_scores_reproducible_with_seed():
    df = _unlabeled_df()
    out1 = AnomalyDetection(iforest_params={"n_estimators": 50, "n_jobs": 1}).run(
        AnalysisContext(df=df, cfg=Config(random_state=7))
    )
    out2 = AnomalyDetection(iforest_params={"n_estimators": 50, "n_jobs": 1}).run(
        AnalysisContext(df=df, cfg=Config(random_state=7))
    )
    assert np.allclose(out1["scores"]["ensemble"], out2["scores"]["ensemble"])


# ── separability ────────────────────────────────────────────────────────────


def test_separable_classes_get_small_p():
    ctx = AnalysisContext(df=_labeled_df(separable=True), cfg=Config(), target_col="class")
    out = SeparabilityTest(n_permutations=50, rf_params={"n_estimators": 50, "n_jobs": 1}).run(ctx)
    s = out["summary"].iloc[0]
    assert s["cv_balanced_accuracy"] > 0.85
    assert s["perm_p_value"] < 0.05
    assert s["verdict"] == "separable"


def test_random_labels_are_not_separable():
    ctx = AnalysisContext(df=_labeled_df(separable=False), cfg=Config(), target_col="class")
    out = SeparabilityTest(n_permutations=50, rf_params={"n_estimators": 50, "n_jobs": 1}).run(ctx)
    s = out["summary"].iloc[0]
    assert s["perm_p_value"] > 0.05
    assert s["verdict"] == "not separable"


# ── clustering without labels ───────────────────────────────────────────────


@pytest.fixture
def two_groups() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    level = np.repeat([0.0, 8.0], 40)
    return pl.DataFrame({f"f{i}": rng.normal(level, 1) for i in range(4)})


def test_clustering_runs_without_labels(two_groups, tmp_path):
    run = Run(two_groups)
    clusters = run.clustering()
    assert clusters.scalars["best_k"] == 2
    assert "ARI" not in clusters.frames["metrics"] and "y_true" not in clusters.arrays
    assert "true_class" not in clusters.frames["embedding"]
    summary = run.cluster_validation().frames["summary"].iloc[0]
    assert summary["hopkins"] > 0.6 and np.isnan(summary["ari"])

    run.save(tmp_path, name="r")
    for results in (run.ctx.results, ResultStore(tmp_path).load_run("r")):
        titles = [t for t, _ in figures_for_run(results)["clustering"]]
        assert any("embedding" in t for t in titles) and "Cluster quality" in titles
        assert not any("class" in t for t in titles)
    plt.close("all")


def test_cluster_validation_alone_picks_k_without_labels(two_groups):
    labels = Run(two_groups).cluster_validation().arrays["labels_used"]
    assert len(set(labels)) == 2


def test_every_analysis_runs_exactly_when_it_says_it_can(two_groups):
    """What needs_labels promises is what the README, the runner and the agent rely on."""
    df = two_groups.with_columns(timestamp=pl.int_range(pl.len()))
    can = {n for n, cls in _ANALYSES.items() if getattr(cls, "needs_labels", "full") == "none"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert set(Run(df).run_all()) == can
    assert {"anomaly", "clustering", "changepoint", "correlation_structure"} <= can


def test_run_all_does_not_need_a_positive_class(two_groups):
    labelled = two_groups.with_columns(pl.Series("class", ["a"] * 40 + ["b"] * 40))
    names = ["pu_learning", "anomaly"]
    run = Run(labelled, target_col="class")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("tessa.run._ANALYSES", {n: _ANALYSES[n] for n in names})
        assert set(run.run_all()) == {"anomaly"}
        assert set(run.run_all(pu_learning={"positive_label": "a"})) == set(names)


# ── tables of windows ───────────────────────────────────────────────────────


def _random_labels(seed: int, windows: int) -> AnalysisContext:
    """Events that differ from each other, with classes that mean nothing."""
    rng = np.random.default_rng(seed)
    events = [(a, e, rng.normal(size=3)) for a in range(6) for e in range(4)]
    rows = [
        {"event_id": f"{a}_{e}", "asset_id": f"T{a}", "class": "ab"[e % 2]}
        | {f"f{i}": level[i] + 0.2 * rng.normal() for i in range(3)}
        for a, e, level in events
        for _ in range(windows)
    ]
    return AnalysisContext(df=pl.DataFrame(rows), cfg=Config(random_state=0), target_col="class")


def test_windows_of_one_event_do_not_make_random_labels_separable():
    """Shuffled row by row, most of these came out as separable."""
    params = dict(n_estimators=10, n_jobs=1, random_state=None)
    test = SeparabilityTest(n_permutations=30, rf_params=params)
    verdicts = [
        test.run(_random_labels(seed, windows=12))["summary"]["verdict"].iloc[0]
        for seed in range(8)
    ]
    assert verdicts.count("separable") <= 2


def test_shuffling_keeps_one_label_per_event():
    y = np.repeat([0, 1, 0, 1], 3)
    events, assets = np.repeat(["e2", "e1", "e4", "e3"], 3), np.repeat(["A", "A", "B", "B"], 3)
    rng = np.random.RandomState(0)
    for groups in (None, assets):
        for _ in range(10):
            shuffled = _shuffle(y, groups, rng, events).reshape(4, 3)
            assert (shuffled == shuffled[:, :1]).all() and shuffled[:, 0].sum() == 2
            if groups is not None:
                assert shuffled[:2, 0].sum() == 1


@pytest.mark.parametrize("analysis", [DistributionAnalysis(), PairwiseSeparability()])
def test_p_values_that_count_rows_warn_about_windows(analysis):
    with pytest.warns(UserWarning, match="24 events"):
        analysis.run(_random_labels(0, windows=3))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        analysis.run(_random_labels(0, windows=1))
