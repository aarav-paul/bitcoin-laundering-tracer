"""Train and test GraphSAGE, a neural network that also looks at connected transactions.

    uv run python -m tracer.gnn

Same protocol as the baselines: pick settings, the number of training passes and
the F1 cutoff on steps 30-34, retrain on steps 1-34, then score steps 35-49.
Each period is its own graph, so no message can arrive from a later period.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.nn import SAGEConv

from tracer import metrics
from tracer.data import (
    ILLICIT, NOT_FEATURES, UNKNOWN, check_no_future, load_transactions, split_by_time,
)
from tracer.download import RAW_DIR
from tracer.evaluation import evaluate, save

SEEDS = range(5)
GRID = {"hidden": [64, 128], "layers": [2, 3], "illicit_weight": [1.0, 5.0]}
MAX_EPOCHS, CHECK_EVERY = 300, 10


@dataclass
class Graph:
    x: torch.Tensor      # one row of features per transaction
    edges: torch.Tensor  # 2 x N row numbers; each link appears in both directions
    y: torch.Tensor      # 1 illicit, 0 otherwise
    known: torch.Tensor  # False for unlabeled transactions


def fit_scaler(past: pd.DataFrame) -> StandardScaler:
    return StandardScaler().fit(past.drop(columns=NOT_FEATURES))


def make_graph(txs: pd.DataFrame, edges: pd.DataFrame, scaler: StandardScaler) -> Graph:
    """Build the graph of one period, using only links between its transactions."""
    # Some readable features have extreme outliers, which destabilize training.
    x = scaler.transform(txs.drop(columns=NOT_FEATURES)).clip(-10, 10)

    row = pd.Series(np.arange(len(txs)), index=txs["txId"].to_numpy())
    links = pd.DataFrame({"a": edges["txId1"].map(row), "b": edges["txId2"].map(row)})
    links = links.dropna().to_numpy().astype(np.int64).T
    step = txs["step"].to_numpy()
    if (step[links[0]] != step[links[1]]).any():
        raise ValueError("an edge connects two time steps")

    return Graph(
        x=torch.tensor(x, dtype=torch.float32),
        edges=torch.tensor(np.hstack([links, links[::-1]])),
        y=torch.tensor((txs["class"] == ILLICIT).to_numpy(), dtype=torch.float32),
        known=torch.tensor((txs["class"] != UNKNOWN).to_numpy()),
    )


class GraphSAGE(nn.Module):
    """Each layer mixes a transaction's own features with its neighbours' average."""

    def __init__(self, inputs: int, hidden: int, layers: int):
        super().__init__()
        self.convs = nn.ModuleList(
            SAGEConv(inputs if i == 0 else hidden, hidden) for i in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, edges):
        for conv, norm in zip(self.convs, self.norms):
            x = self.dropout(torch.relu(norm(conv(x, edges))))
        return self.out(x).squeeze(1)


def train(graph: Graph, settings: dict, epochs: int, seed: int, check=None) -> GraphSAGE:
    """Fit on the labeled transactions. `check(epoch, model)` runs every few epochs."""
    torch.manual_seed(seed)
    model = GraphSAGE(graph.x.shape[1], settings["hidden"], settings["layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(settings["illicit_weight"]))
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(graph.x, graph.edges)[graph.known], graph.y[graph.known])
        loss.backward()
        optimizer.step()
        if check and epoch % CHECK_EVERY == 0:
            check(epoch, model)
    return model


@torch.no_grad()
def predict(model: GraphSAGE, graph: Graph) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(graph.x, graph.edges)).numpy()


def load():
    return split_by_time(load_transactions()), pd.read_csv(RAW_DIR / "txs_edgelist.csv")


def start_worker(threads: int) -> None:
    """Give each worker process its own copy of the data and a share of the CPU."""
    global DATA
    torch.set_num_threads(threads)
    DATA = load()


def tune_one(settings: dict) -> dict:
    """Train on steps 1-29 and find the best stopping point on steps 30-34."""
    split, edges = DATA
    scaler = fit_scaler(split.train)
    tune_graph = make_graph(split.tune, edges, scaler)
    known = tune_graph.known.numpy()
    y = tune_graph.y.numpy()[known]
    best = {"tune_pr_auc": -1.0}

    def check(epoch, model):
        scores = predict(model, tune_graph)[known]
        value = metrics.pr_auc(y, scores)
        if value > best["tune_pr_auc"]:
            best.update(tune_pr_auc=value, cutoff=metrics.best_f1_threshold(y, scores),
                        settings={**settings, "epochs": epoch})

    train(make_graph(split.train, edges, scaler), settings, MAX_EPOCHS, 0, check)
    return best


def score_seed(settings: dict, seed: int) -> np.ndarray:
    """Retrain on steps 1-34 and score every transaction in steps 35-49."""
    split, edges = DATA
    past = pd.concat([split.train, split.tune])
    check_no_future(past, split.test)
    scaler = fit_scaler(past)
    model = train(make_graph(past, edges, scaler), settings, settings["epochs"], seed)
    return predict(model, make_graph(split.test, edges, scaler))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test GraphSAGE.")
    parser.add_argument("--workers", type=int, default=4, help="models to train at once")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per model")
    args = parser.parse_args()

    with ProcessPoolExecutor(args.workers, initializer=start_worker,
                             initargs=(args.threads,)) as pool:
        tried = list(pool.map(tune_one, ParameterGrid(GRID)))
        for t in tried:
            print(f"tried {t['settings']}: tune PR-AUC {t['tune_pr_auc']:.3f}", flush=True)
        best = max(tried, key=lambda t: t["tune_pr_auc"])
        scores = np.array(list(pool.map(score_seed, [best["settings"]] * len(SEEDS), SEEDS)))

    test = load()[0].test
    save({"model": "graphsage", **best, "seeds": len(scores),
          "test": evaluate(test, scores, best["cutoff"])}, test, scores)


if __name__ == "__main__":
    main()
