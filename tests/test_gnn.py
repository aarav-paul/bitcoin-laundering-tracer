import numpy as np
import pandas as pd
import pytest
import torch

from tracer.gnn import GraphSAGE, fit_scaler, make_graph, predict, train, trim

SETTINGS = {"hidden": 8, "layers": 2, "illicit_weight": 1.0}


@pytest.fixture
def txs():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "txId": np.arange(100, 140), "step": np.repeat([1, 2], 20),
        "class": np.tile([1, 2, 3, 2], 10),
        "f1": rng.normal(size=40), "f2": rng.normal(size=40),
    })


# 100-101-102 is a chain. 110 has no links.
EDGES = pd.DataFrame({"txId1": [100, 101, 120], "txId2": [101, 102, 121]})


def test_links_are_two_way_and_stay_inside_the_period(txs):
    graph = make_graph(txs[txs["step"] == 1], EDGES, fit_scaler(txs))
    assert set(map(tuple, graph.edges.T.tolist())) == {(0, 1), (1, 0), (1, 2), (2, 1)}


def test_edges_between_steps_are_rejected(txs):
    crossing = pd.DataFrame({"txId1": [100], "txId2": [120]})
    with pytest.raises(ValueError, match="two time steps"):
        make_graph(txs, crossing, fit_scaler(txs))


def test_scores_depend_on_linked_transactions_only(txs):
    scaler = fit_scaler(txs)
    graph = make_graph(txs, EDGES, scaler)
    model = train(graph, SETTINGS, epochs=5, seed=0)
    before = predict(model, graph)
    graph.x[2] += 5  # transaction 102: linked to 100 through 101, not to 110
    after = predict(model, graph)
    assert after[0] != before[0]
    assert after[10] == before[10]


def test_unlabeled_transactions_do_not_act_as_licit_examples(txs):
    graph = make_graph(txs, EDGES, fit_scaler(txs))
    first = train(graph, SETTINGS, epochs=5, seed=0)
    graph.y[~graph.known] = 1.0  # must be ignored
    second = train(graph, SETTINGS, epochs=5, seed=0)
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("layers", [2, 3])
def test_trimmed_training_gives_identical_scores(layers):
    rng = np.random.default_rng(1)
    n = 300
    txs = pd.DataFrame({"txId": np.arange(n), "step": 1,
                        "class": rng.choice([1, 2, 3], n, p=[0.05, 0.15, 0.8]),
                        "f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    edges = pd.DataFrame(rng.integers(n, size=(350, 2)), columns=["txId1", "txId2"])
    graph = make_graph(txs, edges, fit_scaler(txs))
    part = trim(graph, layers)
    assert len(part.x) < n  # something was trimmed
    model = GraphSAGE(2, 16, layers).eval()
    full = model(graph.x, graph.edges)[graph.known]
    torch.testing.assert_close(model.forward_trimmed(part), full)
