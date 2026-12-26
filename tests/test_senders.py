import numpy as np
import pandas as pd
import pytest

from tracer.senders import sender_groups, unseen_in_test

TXS = pd.DataFrame({"txId": [1, 2, 3, 4]})


def test_wallets_spent_together_are_one_sender():
    # 1 uses wallet a, 2 uses a and b, 3 uses b: a chain. 4 is separate.
    links = pd.DataFrame({"input_address": ["a", "a", "b", "b", "c"], "txId": [1, 2, 2, 3, 4]})
    groups = sender_groups(TXS, links)
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_transactions_without_a_sender_are_rejected():
    with pytest.raises(ValueError, match="no sender"):
        sender_groups(TXS, pd.DataFrame({"input_address": ["a"], "txId": [1]}))


def test_unseen_comparison_exposes_memorized_senders():
    """A model that only spares licit senders it has seen should look worse on new ones."""
    n = 400
    classes = np.tile([1, 2, 2, 2], n // 4)
    test = pd.DataFrame({"step": np.repeat([35, 36], n // 2), "class": classes})
    seen = (classes == 2) & (np.arange(n) % 2 == 0)
    rng = np.random.default_rng(0)
    scores = np.where(seen, 0.1, 0.6 + 0.1 * rng.random(n))[None]
    got = unseen_in_test(test, seen, scores, cutoff=0.5)
    assert got["licit_flagged_seen"] == 0 and got["licit_flagged_unseen"] == 1
    assert got["pr_auc_unseen"] < got["pr_auc_control"]
