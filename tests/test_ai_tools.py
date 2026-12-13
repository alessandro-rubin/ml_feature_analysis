"""The tool surface, end to end, with no model and no network.

This is the offline proof that an AI-authored feature reaches the analyses.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from tessa import Config
from tessa.ai import tools
from tessa.ai.catalog import analyses_by_rows
from tessa.ai.demo_data import generate
from tessa.ai.session import drop_session
from tessa.run import Run


def _ok(payload: dict) -> dict:
    assert "error" not in payload, payload.get("error")
    json.dumps(payload)  # every payload must survive the wire
    return payload


@pytest.fixture
def sid(synthetic_root, synthetic_labels, tmp_path):
    out = _ok(
        tools.create_session(
            data_root=str(synthetic_root),
            labels_path=str(synthetic_labels),
            output_dir=str(tmp_path / "out"),
        )
    )
    session_id = out["session_id"]
    yield session_id
    drop_session(session_id)


@pytest.fixture
def built(sid):
    _ok(tools.build_events(sid))
    return sid


# ── session + discovery ──────────────────────────────────────────────────────


def test_create_session_reports_classes_and_assets(sid):
    out = _ok(tools.describe_data(sid))
    assert out["class_counts"] == {"calm": 12, "jittery": 12}
    assert out["assets"] == ["A1", "A2", "A3"]
    assert "vibration" in out["numeric_channels"]
    assert out["numeric_channels"] and "timestamp" not in out["numeric_channels"]


def test_create_session_rejects_a_missing_root(tmp_path):
    err = tools.create_session(data_root=str(tmp_path / "nope"))["error"]
    assert err["type"] == "NotFound"


def test_list_capabilities_exposes_the_expression_language(sid):
    out = _ok(tools.list_capabilities(sid))
    assert "rolling_std" in out["expression_language"]["expression_methods"]
    assert "mean" in out["aggregators"]
    assert out["features"] == []
    assert "separability" in out["analyses"]


# ── order enforcement ────────────────────────────────────────────────────────


def test_materialize_before_build_is_an_actionable_error(sid):
    err = tools.materialize(sid)["error"]
    assert err["type"] == "OrderError"
    assert "build_events" in err["hint"]


def test_run_analysis_before_materialize_is_an_actionable_error(built):
    err = tools.run_analysis(built, "importance")["error"]
    assert err["type"] == "OrderError"
    assert "materialize" in err["hint"]


def test_unknown_session_error_is_recoverable(built):
    err = tools.describe_data("nosuchid")["error"]
    assert built in err["message"]


def test_unknown_analysis_lists_valid_names(built):
    _ok(tools.materialize(built))
    err = tools.run_analysis(built, "importance_test")["error"]
    assert err["type"] == "UnknownAnalysis"
    assert "separability" in err["valid"]


def test_unknown_parameter_lists_valid_parameters(built):
    _ok(tools.materialize(built))
    err = tools.run_analysis(built, "pairwise", params={"topn": 3})["error"]
    assert "top_n" in err["message"]


# ── feature invention ────────────────────────────────────────────────────────


def test_preview_does_not_register(built):
    out = _ok(tools.preview_feature(built, 'pl.col("vibration").rolling_std(15)'))
    assert out["deps"] == ["vibration"]
    assert out["null_fraction"] > 0  # rolling window leaves a leading gap
    assert _ok(tools.list_capabilities(built))["features"] == []


def test_preview_rejects_an_unsafe_expression(built):
    err = tools.preview_feature(built, '__import__("os").getcwd()')["error"]
    assert err["type"] == "ExpressionError"
    assert "list_capabilities" in err["hint"]


def test_preview_reports_a_bad_channel_name_usefully(built):
    err = tools.preview_feature(built, 'pl.col("no_such_channel").abs()')["error"]
    assert err["type"] == "PolarsError"
    assert "describe_data" in err["hint"]


def test_create_feature_registers_and_records_a_rationale(built):
    out = _ok(
        tools.create_feature(
            built,
            "vibration__vol",
            'pl.col("vibration").rolling_std(15)',
            rationale="the classes differ in short-timescale volatility",
        )
    )
    assert out["registered"] == "vibration__vol"
    assert "vibration__vol" in _ok(tools.list_capabilities(built))["features"]
    entry = _ok(tools.feature_ledger(built))["entries"][0]
    assert entry["rationale"].startswith("the classes differ")
    assert entry["kind"] == "feature"


def test_create_feature_requires_a_rationale(built):
    err = tools.create_feature(built, "f", 'pl.col("vibration").abs()', rationale=" ")["error"]
    assert err["type"] == "InvalidArgument"


def test_create_feature_refuses_reserved_names(built):
    err = tools.create_feature(built, "asset_id", 'pl.col("vibration").abs()', rationale="x")[
        "error"
    ]
    assert err["type"] == "InvalidArgument"


def test_duplicate_feature_needs_replace(built):
    args = (built, "f", 'pl.col("vibration").abs()')
    _ok(tools.create_feature(*args, rationale="first"))
    err = tools.create_feature(*args, rationale="second")["error"]
    assert err["type"] == "DuplicateName"
    _ok(
        tools.create_feature(
            built, "f", 'pl.col("vibration").diff()', rationale="revised", replace=True
        )
    )


def test_broken_expression_never_enters_the_registry(built):
    tools.create_feature(built, "bad", 'pl.col("vibration").rolling_std()', rationale="x")
    assert "bad" not in _ok(tools.list_capabilities(built))["features"]


def test_custom_aggregator_produces_columns(built):
    _ok(
        tools.create_aggregator(
            built,
            "spread",
            "pl.col(c).quantile(0.9) - pl.col(c).quantile(0.1)",
            rationale="robust spread, insensitive to outliers",
        )
    )
    out = _ok(tools.materialize(built, aggregators=["mean", "spread"]))
    assert any(c.endswith("__spread") for c in out["columns_sample"])


def test_drop_feature_marks_the_ledger(built):
    _ok(tools.create_feature(built, "f", 'pl.col("vibration").abs()', rationale="x"))
    _ok(tools.drop_feature(built, "f"))
    assert _ok(tools.feature_ledger(built))["entries"][0]["verdict"] == "dropped"


def test_seed_builtin_features_registers_a_baseline(built):
    out = _ok(tools.seed_builtin_features(built, sources=["vibration"], windows=[10]))
    assert "vibration__roll_std_10" in out["registered"]
    assert "vibration__diff1" in out["registered"]


# ── materialization ──────────────────────────────────────────────────────────


def test_materialize_excludes_features_by_default(built):
    """`feature_names=None` must mean none — features multiply by aggregators."""
    _ok(
        tools.create_feature(
            built, "vibration__vol", 'pl.col("vibration").rolling_std(15)', rationale="volatility"
        )
    )
    out = _ok(tools.materialize(built))
    assert not any("vibration__vol" in c for c in out["columns_sample"])


def test_materialize_all_features_is_explicit(built):
    _ok(
        tools.create_feature(
            built, "vibration__vol", 'pl.col("vibration").rolling_std(15)', rationale="volatility"
        )
    )
    out = _ok(tools.materialize(built, feature_names="__all__", table_name="aug"))
    assert any(c.startswith("vibration__vol__") for c in out["columns_sample"])


def test_materialize_reports_shape_and_class_counts(built):
    out = _ok(tools.materialize(built))
    assert out["shape"][0] == 24
    assert out["class_counts"] == {"calm": 12, "jittery": 12}


def test_column_budget_refuses_an_explosive_table(built):
    _ok(tools.seed_builtin_features(built, windows=[5, 10, 20, 30]))
    err = tools.materialize(built, feature_names="__all__", max_columns=20)["error"]
    assert err["type"] == "BudgetError"
    assert err["projected_columns"] > 20
    assert "Narrow" in err["hint"]


def test_unknown_feature_and_aggregator_names_are_reported(built):
    assert tools.materialize(built, feature_names=["ghost"])["error"]["type"] == "NotFound"
    assert tools.materialize(built, aggregators=["ghost"])["error"]["type"] == "NotFound"


def test_set_active_table_switches_context(built):
    _ok(tools.materialize(built, table_name="a"))
    _ok(tools.materialize(built, table_name="b"))
    assert _ok(tools.set_active_table(built, "a"))["active_table"] == "a"
    assert tools.set_active_table(built, "ghost")["error"]["type"] == "NotFound"


# ── analysis + results ───────────────────────────────────────────────────────


def test_run_analysis_returns_a_headline_not_the_frames(built):
    _ok(tools.materialize(built))
    out = _ok(tools.run_analysis(built, "importance"))
    assert "frames" not in out
    assert "table" in out["frames_available"]


def test_get_result_pages_into_a_frame(built):
    _ok(tools.materialize(built))
    _ok(tools.run_analysis(built, "importance"))
    listing = _ok(tools.get_result(built, "importance"))
    assert "table" in listing["frames_available"]
    page = _ok(tools.get_result(built, "importance", frame="table", top_n=3))
    assert page["n_rows_returned"] == 3


def test_get_result_before_run_is_an_actionable_error(built):
    _ok(tools.materialize(built))
    err = tools.get_result(built, "importance", frame="table")["error"]
    assert err["type"] == "OrderError"


def test_pairwise_exposes_pairs_long(built):
    """`pairs` is tuple-keyed and lands in `objects`; `pairs_long` is the usable frame."""
    _ok(tools.materialize(built))
    _ok(tools.run_analysis(built, "pairwise"))
    listing = _ok(tools.get_result(built, "pairwise"))
    assert "pairs_long" in listing["frames_available"]
    assert "pairs" not in listing["frames_available"]


def test_characterize_classes_returns_a_digest(built, quick_separability):
    _ok(tools.materialize(built))
    out = _ok(tools.characterize_classes(built))
    assert "verdict" in out["separability"]
    assert "next" in out


# ── the whole point: an invented feature measurably helps ────────────────────


def test_invented_feature_flips_the_separability_verdict(built, quick_separability):
    """The whole thesis, end to end.

    The fixture's classes share every marginal statistic by construction, so a
    period-aggregate table genuinely cannot tell them apart. A single invented
    feature that looks at *ordering* rather than level should move the verdict
    from "not separable" to "separable".
    """
    _ok(tools.materialize(built, aggregators=["mean", "std", "min", "max"], table_name="baseline"))
    _ok(tools.run_analysis(built, "separability", params={"n_permutations": 60}))

    _ok(
        tools.create_feature(
            built,
            "vibration__jerk",
            'pl.col("vibration").diff().abs()',
            rationale="the classes differ in sample-to-sample ordering, not in level, "
            "so a difference-based feature should see what the aggregates cannot",
        )
    )
    _ok(
        tools.materialize(
            built,
            aggregators=["mean", "std", "min", "max"],
            feature_names=["vibration__jerk"],
            table_name="augmented",
        )
    )
    _ok(tools.run_analysis(built, "separability", params={"n_permutations": 60}))

    scored = _ok(tools.score_features(built, table="augmented", baseline_table="baseline"))
    base, aug = scored["baseline_separability"], scored["separability"]

    assert base["verdict"] == "not separable", base
    assert aug["verdict"] == "separable", aug
    assert scored["delta_cv_balanced_accuracy"] > 0.2, scored
    assert aug["perm_p_value"] < 0.05 < base["perm_p_value"]
    assert scored["verdict_changed"] is True

    # The gain is attributed to the feature, and the caution travels with it.
    entry = next(
        e for e in _ok(tools.feature_ledger(built))["entries"] if e["name"] == "vibration__jerk"
    )
    assert "augmented" in entry["metrics"]
    assert entry["metrics"]["augmented"]["best_importance_rank"] == 1
    assert "confirm_on_holdout" in scored["selection_bias_caution"]


# ── persistence ──────────────────────────────────────────────────────────────


def test_save_run_puts_the_ledger_in_the_manifest(built, tmp_path):
    _ok(tools.materialize(built))
    _ok(
        tools.create_feature(
            built, "vibration__vol", 'pl.col("vibration").rolling_std(15)', rationale="volatility"
        )
    )
    _ok(tools.run_analysis(built, "importance"))
    _ok(tools.save_run(built, name="testrun"))

    manifest = json.loads((tmp_path / "out" / "runs" / "testrun" / "manifest.json").read_text())
    ledger = manifest["feature_ledger"]
    assert any(e["expression"] == 'pl.col("vibration").rolling_std(15)' for e in ledger)


def test_save_run_before_any_analysis_is_an_error(built):
    _ok(tools.materialize(built))
    assert tools.save_run(built)["error"]["type"] == "OrderError"


def test_write_report_produces_html(built, tmp_path):
    _ok(tools.materialize(built))
    _ok(tools.run_analysis(built, "importance"))
    out = _ok(tools.write_report(built, path="r.html"))
    report = tmp_path / "out" / "r.html"
    assert report.read_text().lstrip().lower().startswith("<!doctype html")
    assert out["path"].endswith("r.html")


# ── a model must not reach the user's other files ────────────────────────────


def test_a_report_cannot_overwrite_another_file(built, tmp_path):
    _ok(tools.materialize(built))
    _ok(tools.run_analysis(built, "distributions"))
    notes = tmp_path / "notes.html"
    notes.write_text("mine")
    for path in (str(notes), "../notes.html", ".", "run.py"):
        assert tools.write_report(built, path=path)["error"]["type"] == "InvalidArgument"
    assert notes.read_text() == "mine"


@pytest.mark.parametrize("name", ["../../escaped", "a/b", "..", "."])
def test_a_run_cannot_be_saved_elsewhere(built, name):
    _ok(tools.materialize(built))
    _ok(tools.run_analysis(built, "distributions"))
    assert tools.save_run(built, name=name)["error"]["type"] == "InvalidArgument"


def test_only_the_user_can_allow_writing_outside_the_working_directory(
    synthetic_root, tmp_path, monkeypatch
):
    here, elsewhere = tmp_path / "here", tmp_path / "elsewhere"
    here.mkdir()
    monkeypatch.chdir(here)
    monkeypatch.delenv("TESSA_OUTPUT_ROOT")
    for output_dir in (str(elsewhere), "../elsewhere"):
        err = tools.create_session(str(synthetic_root), output_dir=output_dir)["error"]
        assert err["type"] == "InvalidArgument" and "TESSA_OUTPUT_ROOT" in err["hint"]
    drop_session(_ok(tools.create_session(str(synthetic_root)))["session_id"])

    monkeypatch.setenv("TESSA_OUTPUT_ROOT", str(tmp_path))
    drop_session(
        _ok(tools.create_session(str(synthetic_root), output_dir=str(elsewhere)))["session_id"]
    )


def test_written_paths_stay_relative(synthetic_root, synthetic_labels, tmp_path, monkeypatch):
    """An absolute path would put the user's home folder into the conversation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TESSA_OUTPUT_ROOT")
    sid = _ok(tools.create_session(str(synthetic_root), str(synthetic_labels)))["session_id"]
    _ok(tools.build_events(sid))
    _ok(tools.materialize(sid))
    _ok(tools.run_analysis(sid, "distributions"))
    for out in (tools.write_report(sid), tools.save_run(sid, name="one")):
        assert tmp_path.name not in _ok(out)["path"]
    drop_session(sid)


# ── dispatch ─────────────────────────────────────────────────────────────────


def test_call_tool_dispatches_and_validates(built):
    assert _ok(tools.call_tool("list_capabilities", {"session_id": built}))
    assert tools.call_tool("nope", {})["error"]["type"] == "UnknownTool"
    bad = tools.call_tool("list_capabilities", {"wrong_arg": 1})["error"]
    assert bad["type"] == "InvalidArgument" and "Signature" in bad["hint"]


def test_every_tool_has_a_docstring_with_args_and_returns():
    for fn in tools.TOOL_FUNCTIONS:
        doc = fn.__doc__ or ""
        assert "Returns:" in doc, fn.__name__
        params = [p for p in tools.inspect.signature(fn).parameters]
        if params:
            assert "Args:" in doc, fn.__name__


@pytest.mark.parametrize(
    "auc,says", [(1.0, "separated by a single"), (0.8, "in part"), (0.6, "No single feature")]
)
def test_the_advice_fits_the_evidence(auc, says):
    """It used to say that nothing separates the pair, whatever the AUC."""
    pairs = pd.DataFrame(
        {"class_a": ["x", "x"], "class_b": ["y", "y"], "auc": [0.5, auc], "feature": ["f", "g"]}
    )
    run = SimpleNamespace(ctx=SimpleNamespace(results={"pairwise": {"pairs_long": pairs}}))
    pair = tools._weakest_pair(run)
    assert pair["best_feature_auc"] == auc and says in pair["interpretation"]


def test_score_features_says_which_analysis_failed(built, monkeypatch, quick_separability):
    _ok(tools.materialize(built))
    _ok(tools.materialize(built, table_name="other"))
    real = Run.run

    def run(self, name, **kwargs):
        if name == "separability":
            raise ValueError("simulated")
        return real(self, name, **kwargs)

    monkeypatch.setattr(Run, "run", run)
    out = _ok(tools.score_features(built, table="other", baseline_table="baseline"))
    assert out["skipped"] == ["separability: ValueError: simulated"]
    assert out["baseline_skipped"] == out["skipped"]


# ── lists sent as text ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "sent,columns",
    [
        ('["vibration", "pressure"]', {"vibration__mean", "pressure__mean"}),
        ("['vibration', 'pressure']", {"vibration__mean", "pressure__mean"}),
        ("vibration", {"vibration__mean"}),
        ("", {"vibration__mean", "pressure__mean", "temperature__mean"}),
    ],
)
def test_a_list_sent_as_text_is_read_as_a_list(built, sent, columns):
    out = _ok(tools.materialize(built, sources=sent, aggregators='["mean"]'))
    assert {c for c in out["columns_sample"] if c.endswith("__mean")} == columns


@pytest.mark.parametrize("sent", ["__all__", '["__all__"]', ["__all__"]])
def test_all_features_can_be_requested_in_any_form(built, sent):
    _ok(tools.seed_builtin_features(built, sources='["vibration"]', kinds="diff1"))
    out = _ok(tools.materialize(built, feature_names=sent))
    assert "vibration__diff1__mean" in out["columns_sample"]


@pytest.mark.parametrize("feature_names", [["vibration__jerk"], "__all__"])
def test_narrowing_the_sources_keeps_the_requested_features(built, feature_names):
    """The feature used to vanish while the ledger said it was in the table."""
    _ok(
        tools.create_feature(
            built, "vibration__jerk", 'pl.col("vibration").diff().abs()', rationale="ordering"
        )
    )
    for sources in (["vibration"], ["vibration", "vibration__jerk"]):
        out = _ok(
            tools.materialize(
                built, sources=sources, aggregators=["mean"], feature_names=feature_names
            )
        )
        means = [c for c in out["columns_sample"] if c.endswith("__mean")]
        assert sorted(means) == ["vibration__jerk__mean", "vibration__mean"]


def test_an_unknown_feature_sent_as_text_is_named_whole(built):
    err = tools.materialize(built, feature_names='["nope"]')["error"]
    assert "['nope']" in err["message"]


# ── holdout ──────────────────────────────────────────────────────────────────


def test_holdout_assets_are_hidden_then_usable_for_confirmation(
    synthetic_root, synthetic_labels, tmp_path
):
    """Held-out assets must be invisible during exploration and available once."""
    sid = _ok(
        tools.create_session(
            data_root=str(synthetic_root),
            labels_path=str(synthetic_labels),
            output_dir=str(tmp_path / "out"),
            holdout_assets=["A3"],
        )
    )["session_id"]
    try:
        built = _ok(tools.build_events(sid))
        assert built["holdout_excluded"] == ["A3"]
        assert "A3" not in built["events_per_asset"]

        _ok(
            tools.create_feature(
                sid, "vibration__jerk", 'pl.col("vibration").diff().abs()', rationale="ordering"
            )
        )
        _ok(tools.materialize(sid, feature_names=["vibration__jerk"]))

        out = _ok(tools.confirm_on_holdout(sid))
        assert out["holdout_assets"] == ["A3"]
        assert out["n_events"] == 8  # A3 only
        assert out["holdout"]["balanced_accuracy"] >= 0.75
        assert out["holdout"]["n_training_rows"] == 16  # A1 and A2
    finally:
        drop_session(sid)


def test_holdout_scores_the_chosen_table_not_everything_registered(tmp_path):
    """The raw aggregates are blind here; a registered feature must not rescue them."""
    # One miss among a single asset's 8 events is already p > 0.05: hold out two.
    root, labels = generate(tmp_path / "data", assets=[f"A{i}" for i in range(1, 7)])
    sid = _ok(
        tools.create_session(
            data_root=str(root),
            labels_path=str(labels),
            output_dir=str(tmp_path / "out"),
            holdout_assets=["A5", "A6"],
        )
    )["session_id"]
    try:
        _ok(tools.build_events(sid))
        jerk = dict(expression='pl.col("vibration").diff().abs()', rationale="ordering")
        _ok(tools.create_feature(sid, "vibration__jerk", **jerk))
        _ok(tools.materialize(sid, sources=["vibration"], table_name="blind"))
        _ok(tools.materialize(sid, feature_names=["vibration__jerk"], table_name="sighted"))
        _ok(tools.drop_feature(sid, "vibration__jerk"))

        blind = _ok(tools.confirm_on_holdout(sid, table="blind"))["holdout"]
        assert blind["n_features"] == 4
        assert blind["verdict"] == "not confirmed"
        # A table outlives the features it was built from.
        sighted = _ok(tools.confirm_on_holdout(sid, table="sighted"))["holdout"]
        assert sighted["verdict"] == "confirmed"
    finally:
        drop_session(sid)


def test_confirm_on_holdout_requires_a_reserved_holdout(built):
    _ok(tools.materialize(built))
    err = tools.confirm_on_holdout(built)["error"]
    assert err["type"] == "InvalidArgument"
    assert "holdout_assets" in err["hint"]


# ── data without classes ─────────────────────────────────────────────────────


def _open(root, labels, path, **kwargs) -> str:
    labels.write_parquet(path / "windows.parquet")
    created = tools.create_session(
        data_root=str(root), labels_path=str(path / "windows.parquet"), **kwargs
    )
    session_id = _ok(created)["session_id"]
    _ok(tools.build_events(session_id))
    return session_id


@pytest.fixture
def unlabelled(synthetic_root, synthetic_labels, tmp_path):
    windows = pl.read_parquet(synthetic_labels).with_columns(pl.lit(None).alias("class"))
    session_id = _open(synthetic_root, windows, tmp_path)
    yield session_id
    drop_session(session_id)


def test_without_labels_the_session_says_what_to_pass(synthetic_root):
    out = _ok(tools.create_session(data_root=str(synthetic_root)))
    assert "every='1d'" in out["note"] and "every" in out["next"]
    assert "every='1d'" in tools.build_events(out["session_id"])["error"]["hint"]
    drop_session(out["session_id"])


def test_recordings_are_cut_into_windows_without_labels(synthetic_root):
    session_id = _ok(tools.create_session(data_root=str(synthetic_root)))["session_id"]
    described = _ok(tools.describe_data(session_id))
    assert described["recorded"]["step"] == "0:01:00"
    every = described["suggested_window"]
    built = _ok(tools.build_events(session_id, every=every))
    assert built["events_per_asset"] == {"A1": 16, "A2": 16, "A3": 16} and every == "1h"
    assert "create_residuals" in built["next"]
    _ok(tools.materialize(session_id, aggregators=["mean"]))
    _ok(tools.run_analysis(session_id, "deviations"))  # windows follow each other already
    assert "frame" in _ok(tools.get_result(session_id, "deviations", frame="findings"))
    assert _ok(tools.build_events(session_id, every="2h"))["n_events"] == 24
    drop_session(session_id)


def test_labelled_events_are_not_cut_into_windows(sid):
    assert "kind='tumbling'" in tools.build_events(sid, every="1h")["error"]["hint"]


def test_residuals_become_features_with_a_record(built, tmp_path):
    out = _ok(
        tools.create_residuals(
            built,
            ["vibration", "pressure"],
            ["temperature"],
            "a test",
            only_when='pl.col("temperature") > 19',
            memory=[5],
        )
    )
    assert [r["feature"] for r in out["registered"]] == [
        "vibration__residual",
        "pressure__residual",
    ]
    assert all(r["explained"] < 0.1 for r in out["registered"])  # they are unrelated
    _ok(tools.materialize(built, feature_names=["vibration__residual"]))
    entry = _ok(tools.feature_ledger(built))["entries"][0]
    assert entry["kind"] == "residual" and "only when" in entry["expression"]
    assert "coefficients" not in entry["preview"]  # they are in the saved run
    _ok(tools.run_analysis(built, "anomaly"))
    path = _ok(tools.save_run(built, name="r"))["path"]
    manifest = json.loads((Path(path) / "manifest.json").read_text())
    assert "A1" in manifest["feature_ledger"][0]["preview"]["coefficients"]


@pytest.mark.parametrize(
    "arguments, complaint",
    [
        ({"channels": ["vibration"], "drivers": ["vibration"]}, "explain themselves"),
        ({"channels": ["vibration"], "drivers": ["nope"]}, "Unknown"),
        ({"channels": ["vibration"], "drivers": ["pressure"], "memory": [1]}, "memory"),
        (
            {
                "channels": ["vibration"],
                "drivers": ["pressure"],
                "only_when": 'pl.col("pressure") > 1e9',
            },
            "could be fitted",
        ),
    ],
)
def test_residuals_refuse_mistakes(built, arguments, complaint):
    error = tools.create_residuals(built, rationale="a test", **arguments)["error"]
    assert complaint in error["message"]


def test_windows_without_classes_can_be_explored(unlabelled):
    assert _ok(tools.describe_data(unlabelled))["class_counts"] == {"unlabelled": 24}
    row = _ok(tools.profile_channels(unlabelled))["rows"][0]
    assert list(row["by_class"]) == ["unlabelled"] and not row["differs"]
    series = _ok(tools.view_series(unlabelled, ["vibration"], points=4))
    assert series["events_per_class"] == {"unlabelled": 24}
    _ok(tools.relate_channels(unlabelled))
    _ok(tools.create_feature(unlabelled, "jerk", 'pl.col("vibration").diff().abs()', "movement"))
    _ok(tools.materialize(unlabelled, feature_names=["jerk"]))
    for name in ("anomaly", "clustering", "cluster_validation", "correlation_structure"):
        _ok(tools.run_analysis(unlabelled, name))


def test_comparing_classes_that_do_not_exist_is_explained(unlabelled):
    _ok(tools.materialize(unlabelled))
    idea = {"name": "jerk", "expression": 'pl.col("vibration").diff()', "rationale": "movement"}
    for attempt in (
        tools.search_features(unlabelled),
        tools.characterize_classes(unlabelled),
        tools.score_features(unlabelled),
        tools.try_features(unlabelled, [idea]),
    ):
        assert attempt["error"]["type"] == "NoClasses"
        assert "clustering" in attempt["error"]["hint"]
    # Excluding a channel rebuilds the table, with nothing to characterize.
    assert _ok(tools.exclude_channels(unlabelled, ["pressure"], "broken"))["rebuilt"]


def test_unlabelled_events_next_to_labelled_ones_are_no_class(
    synthetic_root, synthetic_labels, tmp_path
):
    some = pl.int_range(pl.len()) % 4 == 0
    labels = pl.read_parquet(synthetic_labels).with_columns(
        pl.when(some).then(None).otherwise(pl.col("class")).alias("class")
    )
    session_id = _open(synthetic_root, labels, tmp_path)
    assert _ok(tools.describe_data(session_id))["class_counts"]["unlabelled"] == 6
    rows = _ok(tools.profile_channels(session_id))["rows"]
    assert set(rows[0]["by_class"]) == {"calm", "jittery"}
    _ok(tools.materialize(session_id))
    assert _ok(tools.run_analysis(session_id, "label_spreading"))["scalars"]["n_unlabeled"] == 6
    drop_session(session_id)


@pytest.mark.parametrize("name", analyses_by_rows("over_time"))
def test_analyses_over_time_want_windows(synthetic_root, synthetic_labels, tmp_path, name):
    """On one row per event they found nothing, which read as: nothing changed."""
    scattered = pl.int_range(pl.len()).over("asset_id").is_in([0, 1, 4, 7])
    labels = pl.read_parquet(synthetic_labels).filter(scattered)
    session_id = _open(synthetic_root, labels, tmp_path)
    _ok(tools.materialize(session_id))
    error = tools.run_analysis(session_id, name)["error"]
    assert "one row per event" in error["message"] and "tumbling" in error["hint"]
    _ok(tools.materialize(session_id, kind="tumbling", every="10m", table_name="windows"))
    _ok(tools.run_analysis(session_id, name))
    drop_session(session_id)


# ── what the payloads count and which names are free ─────────────────────────


def test_counts_hold_for_any_asset_name_and_label_column(tmp_path):
    root, path = generate(tmp_path / "data", assets=["WT_01", "WT_02"])
    labels = pl.read_parquet(path).with_columns(severity=pl.int_range(pl.len()))
    session_id = _open(root, labels, tmp_path)
    assert tools.build_events(session_id)["events_per_asset"] == {"WT_01": 8, "WT_02": 8}
    for table in ({}, {"kind": "tumbling", "every": "1h"}):
        assert _ok(tools.materialize(session_id, **table))["n_feature_columns"] == 3 * 4
    drop_session(session_id)


@pytest.mark.parametrize("name", ["pressure", "site"])
def test_a_feature_cannot_take_the_place_of_a_column(built, name):
    """It used to replace the channel in every table built afterwards."""
    error = tools.create_feature(built, name, 'pl.col("vibration") * 2', "a test")["error"]
    assert "reserved" in error["message"]


def test_the_agent_is_warned_about_p_values_on_windows(built, quick_separability):
    _ok(tools.materialize(built))
    assert "caution" not in _ok(tools.characterize_classes(built))
    _ok(tools.materialize(built, kind="tumbling", every="1h", table_name="windows"))
    assert "pairwise" in _ok(tools.characterize_classes(built))["caution"]
    assert "caution" in _ok(tools.run_analysis(built, "distributions"))
    assert "caution" not in _ok(tools.run_analysis(built, "separability"))


# ── missing values, warnings, large fleets ───────────────────────────────────


def test_run_analysis_says_what_it_did_about_gaps(built):
    """The agent could not see that rows had gone: the warning went to the server's stderr."""
    gaps = "pl.when(pl.col(c).mean() > pl.col(c).median()).then(pl.col(c).mean())"
    _ok(tools.create_aggregator(built, "sometimes", gaps, "Has no value for half of the events."))
    table = _ok(tools.materialize(built, table_name="gaps", aggregators=["sometimes", "std"]))
    said = _ok(tools.run_analysis(built, "distributions"))["scalars"]
    assert said["missing_strategy"] == "by_feature" and said["n_rows_used"] == table["shape"][0]
    said = _ok(tools.run_analysis(built, "anomaly"))["scalars"]
    assert said["missing_strategy"] in ("drop_rows", "largest_block")
    filled = _ok(tools.run_analysis(built, "anomaly", null_policy="impute_median"))["scalars"]
    assert "filled with the median" in filled["missing_values"]
    assert (
        "largest_block" in tools.run_analysis(built, "anomaly", null_policy="x")["error"]["message"]
    )
    assert "complete rows" in _ok(tools.describe_analysis("anomaly"))["missing_values"]


def test_run_analysis_passes_on_what_tessa_warns_about(built):
    _ok(tools.materialize(built, table_name="t", aggregators=["mean"]))
    out = _ok(
        tools.run_analysis(
            built,
            "separability",
            params={"n_permutations": 19, "n_repeats": 1, "group_by_asset": False}
            | {"permute_within_assets": True, "rf_params": {"n_estimators": 5}},
        )
    )
    assert out["scalars"]["verdict"] and out["scalars"]["why"]
    _ok(tools.materialize(built, table_name="w", aggregators=["mean"], kind="tumbling", every="1m"))
    warned = _ok(tools.run_analysis(built, "distributions"))["warnings"]
    assert any("count" in w and "rows as independent" in w for w in warned)


def test_a_fleet_of_thousands_does_not_fill_the_context():
    names = [f"T{i:04d}" for i in range(3000)]
    listed = tools._assets(names)
    assert listed["n_assets"] == 3000 and listed["assets"][-1] == "and 2950 more"
    assert tools._per_asset(dict.fromkeys(names, 7))["median"] == 7
    labels = pl.DataFrame({"asset_id": names * 2, "class": ["a"] * 3000 + ["b"] * 3000})
    assert tools._per_asset_class(labels, Config())[0] == {
        "class": "a",
        "n_assets": 3000,
        "median_events_per_asset": 1.0,
    }
    few = tools._per_asset_class(labels.head(2), Config())
    assert few[0] == {"asset": "T0000", "class": "a", "n": 1}
