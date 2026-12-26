import numpy as np
import pandas as pd
import pytest

from tracer.data import (
    check_no_future, labeled, load_transactions, split_by_time, to_xy,
)
from tracer.download import RAW_DIR


def write_raw(folder, features, classes):
    folder.mkdir()
    features.to_csv(folder / "txs_features.csv", index=False)
    classes.to_csv(folder / "txs_classes.csv", index=False)
    return folder


@pytest.fixture
def raw():
    """A tiny dataset in the real file format: 6 transactions in each of 49 steps."""
    rng = np.random.default_rng(0)
    n = 49 * 6
    features = pd.DataFrame({
        "txId": rng.permutation(n) + 1000,
        "Time step": np.repeat(np.arange(1, 50), 6),
        "Local_feature_1": rng.normal(size=n),
        "fees": rng.random(n),
    })
    classes = pd.DataFrame({"txId": features["txId"], "class": np.tile([1, 2, 3], n // 3)})
    return features, classes


def test_changing_the_future_does_not_change_the_past(raw, tmp_path):
    """The main leak test. It catches scaling, averages or fills that use later steps."""
    features, classes = raw
    before = split_by_time(load_transactions(write_raw(tmp_path / "a", features, classes)))

    future = features["Time step"] >= 35
    features.loc[future, ["Local_feature_1", "fees"]] *= 1000
    classes.loc[future, "class"] = 1
    after = split_by_time(load_transactions(write_raw(tmp_path / "b", features, classes)))

    pd.testing.assert_frame_equal(before.train, after.train)
    pd.testing.assert_frame_equal(before.tune, after.tune)
    assert not before.test.equals(after.test)  # the change did reach the test period


def test_periods_cover_the_planned_steps(raw, tmp_path):
    split = split_by_time(load_transactions(write_raw(tmp_path / "a", *raw)))
    assert set(split.train["step"]) == set(range(1, 30))
    assert set(split.tune["step"]) == set(range(30, 35))
    assert set(split.test["step"]) == set(range(35, 50))


def test_overlapping_periods_are_rejected():
    past = pd.DataFrame({"txId": [1, 2], "step": [1, 5]})
    with pytest.raises(ValueError, match="leak"):
        check_no_future(past, pd.DataFrame({"txId": [3], "step": [5]}))
    with pytest.raises(ValueError, match="both periods"):
        check_no_future(past, pd.DataFrame({"txId": [2], "step": [6]}))


def test_id_step_and_class_are_not_features(raw, tmp_path):
    x, y = to_xy(labeled(load_transactions(write_raw(tmp_path / "a", *raw))))
    assert list(x.columns) == ["Local_feature_1", "fees"]
    assert set(y) == {0, 1}


def test_unknown_transactions_cannot_become_targets(raw, tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        to_xy(load_transactions(write_raw(tmp_path / "a", *raw)))


def test_incomplete_transactions_are_left_out_unless_requested(raw, tmp_path):
    features, classes = raw
    features.loc[0, "fees"] = np.nan
    folder = write_raw(tmp_path / "a", features, classes)
    assert len(load_transactions(folder)) == len(features) - 1
    assert len(load_transactions(folder, include_incomplete=True)) == len(features)


@pytest.mark.skipif(not (RAW_DIR / "txs_features.csv").exists(), reason="data not downloaded")
def test_real_dataset():
    txs = load_transactions()
    split = split_by_time(txs)
    assert len(txs) == 203_769 - 965
    assert (txs["class"] == 1).sum() == 4_545  # no illicit transaction was dropped
    test_classes = split.test["class"].value_counts()
    assert (test_classes[1], test_classes[2]) == (1_083, 15_263)
    assert to_xy(labeled(split.train))[0].shape[1] == 182
