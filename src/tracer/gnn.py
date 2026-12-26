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
from torch_geometric.utils import scatter

from tracer import metrics
from tracer.data import (
    ILLICIT, NOT_FEATURES, UNKNOWN, Split, check_no_future, load_transactions, split_by_time,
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


@dataclass
class Trimmed:
    """The part of a graph that can affect the scores of labeled transactions."""
    x: torch.Tensor
    neighbours: torch.Tensor   # average features of each row's neighbours
    edges: list[torch.Tensor]  # for each layer after the first
    sizes: list[int]           # rows each of those layers has to output
    y: torch.Tensor


def trim(graph: Graph, layers: int) -> Trimmed:
    """Drop work that cannot change the training loss.

    Only labeled transactions count in the loss, so the last layer needs just
    those, the layer before needs their neighbours too, and so on. The first
    layer averages raw features, which never change, so that is done once.
    """
    source, target = graph.edges
    hops = torch.full((len(graph.x),), layers)  # distance to a labeled transaction
    hops[graph.known] = 0
    for hop in range(1, layers):
        reached = source[hops[target] == hop - 1]
        hops[reached] = hops[reached].clamp(max=hop)

    order = torch.argsort(hops, stable=True)
    order = order[hops[order] < layers]
    new_row = torch.full((len(graph.x),), -1)
    new_row[order] = torch.arange(len(order))
    sizes = [int((hops <= layers - 1 - i).sum()) for i in range(1, layers)]
    mean = scatter(graph.x[source], target, dim_size=len(graph.x), reduce="mean")
    source, target = new_row[source], new_row[target]
    return Trimmed(
        x=graph.x[order], neighbours=mean[order], sizes=sizes, y=graph.y[graph.known],
        edges=[torch.stack([source, target])[:, (target >= 0) & (target < size)]
               for size in sizes],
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

    def forward_trimmed(self, graph: Trimmed):
        """Same result as forward() for the labeled transactions, with less work."""
        first = self.convs[0]
        x = first.lin_l(graph.neighbours) + first.lin_r(graph.x)
        x = self.dropout(torch.relu(self.norms[0](x)))
        for conv, norm, edges, size in zip(
                self.convs[1:], self.norms[1:], graph.edges, graph.sizes):
            x = self.dropout(torch.relu(norm(conv((x, x[:size]), edges))))
        return self.out(x).squeeze(1)


def train(graph: Graph, settings: dict, epochs: int, seed: int, check=None) -> GraphSAGE:
    """Fit on the labeled transactions. `check(epoch, model)` runs every few epochs."""
    torch.manual_seed(seed)
    model = GraphSAGE(graph.x.shape[1], settings["hidden"], settings["layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(settings["illicit_weight"]))
    part = trim(graph, settings["layers"])
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model.forward_trimmed(part), part.y)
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


def tune_on(split: Split, edges: pd.DataFrame, settings: dict) -> dict:
    """Train on steps 1-29 and find the best stopping point on steps 30-34."""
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


def score_on(past: pd.DataFrame, test: pd.DataFrame, edges: pd.DataFrame,
             settings: dict, seed: int) -> np.ndarray:
    """Train on everything in `past` and score every transaction in `test`."""
    check_no_future(past, test)
    scaler = fit_scaler(past)
    model = train(make_graph(past, edges, scaler), settings, settings["epochs"], seed)
    return predict(model, make_graph(test, edges, scaler))


def tune_one(settings: dict) -> dict:
    return tune_on(*DATA, settings)


def score_seed(settings: dict, seed: int) -> np.ndarray:
    split, edges = DATA
    return score_on(pd.concat([split.train, split.tune]), split.test, edges, settings, seed)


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
