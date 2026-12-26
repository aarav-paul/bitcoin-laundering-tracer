import numpy as np
import pandas as pd
import pytest

from tracer.links import own_features, rewire


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    txs = pd.DataFrame({"txId": np.arange(200), "step": np.repeat([1, 2], 100)})
    first = rng.integers(100, size=(150, 2))
    edges = pd.DataFrame(np.vstack([first, first + 100]), columns=["txId1", "txId2"])
    return txs, edges


def test_shuffle_changes_partners_but_keeps_steps_and_link_counts(data):
    txs, edges = data
    shuffled = rewire(edges, txs, "shuffled", seed=0)
    assert (shuffled["txId2"] != edges["txId2"]).mean() > 0.9
    assert ((shuffled["txId1"] < 100) == (shuffled["txId2"] < 100)).all()
    for side in ("txId1", "txId2"):
        assert shuffled[side].value_counts().sort_index().equals(
            edges[side].value_counts().sort_index())


def test_shuffle_depends_only_on_seed(data):
    txs, edges = data
    a, b, c = (rewire(edges, txs, "shuffled", seed) for seed in (0, 0, 1))
    assert a.equals(b) and not a.equals(c)


def test_real_and_none(data):
    txs, edges = data
    assert rewire(edges, txs, "real", seed=0).equals(edges)
    assert rewire(edges, txs, "none", seed=0).empty


def test_own_features_drops_everything_built_from_links():
    txs = pd.DataFrame(columns=["txId", "Local_feature_1", "Aggregate_feature_1",
                                "in_txs_degree", "out_txs_degree", "fees"])
    assert list(own_features(txs)) == ["txId", "Local_feature_1", "fees"]
