"""When `separability` says yes, no, or that it cannot tell."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.naive_bayes import GaussianNB

from tessa import Config, Run
from tessa.analysis import separability
from tessa.analysis.separability import _exchange, _same_classes

pytestmark = [pytest.mark.filterwarnings("ignore"), pytest.mark.usefixtures("one_process")]


def _table(
    classes, signal=0.0, seed=0, longer=0.0, later=0.0, level=2.0, lacking=False
) -> pl.DataFrame:
    """One list of classes per asset. Assets have levels of their own.

    The class "b" adds ``signal`` to f0, ``longer`` minutes to an event of an hour and
    ``later`` days to its start, and lacks f1 if ``lacking``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for a, own in enumerate(classes):
        levels = rng.normal(0, level, 3)
        for i, c in enumerate(own):
            start = datetime(2024, 1, 1) + timedelta(days=rng.uniform(0, 100) + later * (c == "b"))
            minutes = 60 + longer * (c == "b") + rng.normal()
            values = levels + rng.normal(size=3) + [signal * (c == "b"), 0, 0]
            rows.append(
                {
                    "event_id": f"{a}_{i}",
                    "asset_id": f"A{a}",
                    "class": c,
                    "event_start": start,
                    "event_end": start + timedelta(minutes=minutes),
                    **{f"f{j}": float(v) for j, v in enumerate(values)},
                }
                | ({"f1": None} if lacking and c == "b" else {})
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def _test(table: pl.DataFrame, **params):
    params = {"n_permutations": 60, "n_repeats": 3} | params
    forest = {"n_estimators": 25, "random_state": 0}
    result = Run(table, "class", Config(data_root=".")).separability(rf_params=forest, **params)
    shortcuts = result.frames["shortcuts"].set_index("shortcut")["cv_balanced_accuracy"]
    return result.frames["summary"].iloc[0], shortcuts


MIXED = [list("abababab")] * 8
PURE = [["a"] * 5, ["b"] * 5] * 6


def test_a_difference_in_the_signal_is_separable():
    for classes in (MIXED, PURE):
        s, _ = _test(_table(classes, signal=8.0))
        assert s["verdict"] == "separable" and s["permutation_null"] == "between_assets"
        assert s["lowest_split"] <= s["cv_balanced_accuracy"] <= s["highest_split"]


class _Quick(GaussianNB):
    """A forest takes minutes here, and the test is about the labels."""

    def __init__(self, n_jobs=None):
        super().__init__()
        self.n_jobs = n_jobs


def test_noise_is_rarely_separable_when_every_asset_has_one_class(monkeypatch):
    """Shuffled one by one, the labels of alike events gave 13 false alarms in 60."""
    monkeypatch.setattr(separability, "RandomForestClassifier", lambda **_: _Quick())
    said = [
        _test(_table(PURE, seed=s), n_permutations=39, n_repeats=2)[0]["verdict"] for s in range(25)
    ]
    assert said.count("separable") <= 3
    assert _test(_table(PURE, signal=8.0))[0]["verdict"] == "separable"


def test_labels_move_between_assets_as_a_set():
    """An asset keeps one class if all have one, whatever their number of events."""
    rng = np.random.RandomState(0)
    assets = np.repeat([0, 1, 2, 3], [2, 3, 5, 4])
    y = np.array([0, 0, 1, 1]).repeat([2, 3, 5, 4])
    seen = set()
    for _ in range(50):
        new = _exchange(y, assets, rng)
        by_asset = [set(new[assets == a]) for a in range(4)]
        assert sorted(by_asset, key=min) == [{0}, {0}, {1}, {1}]
        seen.add(tuple(new))
    assert len(seen) == 6
    assert _same_classes(y, 1 - y) and not _same_classes(y, np.roll(y, 1))


def test_too_few_assets_cannot_tell():
    s, _ = _test(_table([["a"] * 6, ["b"] * 6] * 2, signal=8.0))
    assert s["verdict"] == "undecided" and "too few assets (4)" in s["why"]
    # With both classes on every asset, as many events are enough.
    assert _test(_table([list("ababab")] * 4, signal=8.0))[0]["verdict"] == "separable"


def test_too_few_permutations_cannot_tell():
    s, _ = _test(_table(MIXED, signal=8.0), n_permutations=10)
    assert s["verdict"] == "undecided" and "permutations" in s["why"]


@pytest.mark.parametrize(
    "shortcut, how",
    [("event length", {"longer": 30.0}), ("which values are missing", {"lacking": True})],
)
def test_a_shortcut_that_does_as_well_leaves_it_undecided(shortcut, how):
    # The longer events also have a higher maximum, say: the features do differ.
    s, shortcuts = _test(_table(MIXED, signal=8.0, **how))
    assert shortcuts[shortcut] > 0.95
    assert s["verdict"] == "undecided" and f"{shortcut} alone scores" in s["why"]


def test_the_start_time_is_mentioned_but_does_not_decide():
    """A fault that comes late in the life of a machine is no flaw of the data."""
    s, shortcuts = _test(_table(MIXED, signal=8.0, later=300.0))
    assert shortcuts["start time"] > 0.95
    assert s["verdict"] == "separable" and "slow drift" in s["why"]


def test_windows_of_an_event_do_not_know_its_length():
    """They are equally long, however long the event is."""
    table = _table(MIXED, signal=8.0, longer=30.0)
    windows = pl.concat([table.with_columns(pl.col("f0") + 0.01 * i) for i in range(2)])
    s, shortcuts = _test(windows)
    assert "event length" not in shortcuts.index and s["verdict"] == "separable"


def test_splitting_again_is_left_out_where_it_changes_nothing():
    """With three assets, every split puts each of them in a fold of its own."""
    s, _ = _test(_table([list("ababababab")] * 3, signal=8.0), n_repeats=10)
    assert s["n_repeats"] == 1 and s["verdict"] == "separable"


def test_trees_of_a_large_table_see_a_part_of_it():
    """A thousand forests on all rows of 3000 assets would take hours."""
    ctx = Run(_table(MIXED), "class", Config()).ctx
    assert separability._forest({}, ctx, 200).max_samples is None
    assert separability._forest({}, ctx, 30_000).max_samples == separability.MAX_TREE_ROWS
    assert separability._forest({"max_samples": 0.5}, ctx, 30_000).max_samples == 0.5
