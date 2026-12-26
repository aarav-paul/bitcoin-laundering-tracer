import numpy as np
import pandas as pd
import pytest

from tracer.drift import SIGNALS, alarms, step_signals, summarize, watch

SETTINGS = {"max_depth": 2, "learning_rate": 0.2}


@pytest.fixture
def txs():
    """Ten steps where a high f1 means illicit."""
    rng = np.random.default_rng(0)
    n = 10 * 100
    illicit = rng.random(n) < 0.2
    return pd.DataFrame({
        "txId": np.arange(n), "step": np.repeat(np.arange(1, 11), 100),
        "class": np.where(rng.random(n) < 0.3, 3, np.where(illicit, 1, 2)),
        "f1": rng.normal(size=n) + 3 * illicit, "f2": rng.normal(size=n),
    })


def test_signals_do_not_use_later_steps(txs):
    before = watch(txs, 6, 10, SETTINGS)
    txs.loc[txs["step"] > 8, ["f1", "f2"]] += 50
    after = watch(txs, 6, 10, SETTINGS)
    pd.testing.assert_frame_equal(before.loc[:8], after.loc[:8])
    assert (after.loc[9:, "input_shift"] > before.loc[9:, "input_shift"]).all()


def test_missed_rises_when_illicit_behaviour_changes(txs):
    changed = (txs["step"] == 10) & (txs["class"] == 1)
    txs.loc[changed, "f1"] -= 3  # illicit transactions now look licit
    got = watch(txs, 6, 10, SETTINGS)
    assert got.loc[10, "missed"] > got.loc[7:9, "missed"].max() + 0.3


def test_identical_step_has_no_shift():
    now = pd.DataFrame({"txId": [1, 2], "step": 1, "class": [1, 2], "f1": [0.0, 1.0]})
    scores = np.array([0.9, 0.1])
    got = step_signals(now, scores, now, scores, cutoff=0.5)
    assert got["input_shift"] == got["score_shift"] == got["alert_change"] == 0
    assert (got["illicit"], got["caught"]) == (1, 1)


def test_alarm_fires_only_above_the_rehearsal_maximum():
    rehearsal = pd.DataFrame({s: [0.1, 0.5] for s in SIGNALS})
    live = pd.DataFrame({s: [0.4, 0.5, 0.6, 0.7] for s in SIGNALS}, index=[41, 42, 43, 44])
    limits, fired = alarms(rehearsal, live)
    assert (limits == 0.5).all()
    assert summarize(fired["missed"]) == {
        "false_alarms": [], "first_alarm": 43, "alarms_after": 2}
