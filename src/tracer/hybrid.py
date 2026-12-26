"""Give the tree model information from the graph and see whether it improves.

    uv run python -m tracer.hybrid      # run tracer.gnn first

Two kinds of graph information are added to XGBoost:
- "neighbours": averages of linked transactions' features. No labels involved.
- "gnn": GraphSAGE's score for each transaction.

GraphSAGE scores its own training rows far too well. Feeding those scores to the
trees would teach them to trust it blindly, so every training row is scored by a
GraphSAGE model that never saw that row's time step (see gnn_scores).

PyTorch and XGBoost can crash when loaded together on a Mac. They are imported
inside functions here, so that each worker process only ever loads one.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy import sparse

from tracer import metrics
from tracer.data import NOT_FEATURES, labeled, load_transactions, split_by_time, to_xy
from tracer.download import RAW_DIR
from tracer.evaluation import ROOT, compare, evaluate
from tracer.links import own_features, rewire

SEEDS = range(5)
FOLDS = 4
SCORES = ROOT / "data" / "scores"
VERSIONS = [  # (supplied features, graph information added)
    ("own", ()), ("own", ("neighbours",)), ("own", ("shuffled neighbours",)),
    ("all", ()), ("all", ("neighbours",)), ("all", ("gnn",)), ("all", ("neighbours", "gnn")),
]


def version_name(version: tuple) -> str:
    return " + ".join([version[0], *version[1]])


def neighbour_features(txs: pd.DataFrame, own: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Average the features of senders, receivers and senders' senders.

    Links never cross a time step, so these only use the transaction's own step.
    A transaction with no such neighbours gets a missing value.
    """
    row = pd.Series(np.arange(len(txs)), index=txs["txId"].to_numpy())
    links = pd.DataFrame({"a": edges["txId1"].map(row), "b": edges["txId2"].map(row)})
    source, target = links.dropna().to_numpy().astype(int).T
    senders = sparse.csr_matrix((np.ones(len(source)), (target, source)), shape=(len(txs),) * 2)

    parts = []
    for name, links_to in {"senders": senders, "receivers": senders.T.tocsr(),
                           "senders_of_senders": senders @ senders}.items():
        count = np.asarray(links_to.sum(axis=1)).ravel()
        mean = (links_to @ own.to_numpy()) / np.where(count == 0, np.nan, count)[:, None]
        parts.append(pd.DataFrame(mean.astype("float32"), index=txs.index,
                                  columns=[f"{name}_{c}" for c in own]))
    return pd.concat(parts, axis=1)


def step_blocks(steps: np.ndarray, folds: int = FOLDS) -> list[np.ndarray]:
    """Cut the time steps into consecutive blocks."""
    return np.array_split(np.unique(steps), folds)


# --- GraphSAGE scores (these workers load PyTorch) ---------------------------

def start_gnn_worker() -> None:
    global SPLIT, EDGES
    import torch
    torch.set_num_threads(2)
    SPLIT, EDGES = split_by_time(load_transactions()), pd.read_csv(RAW_DIR / "txs_edgelist.csv")


def gnn_scores(job: tuple) -> pd.Series:
    """Score one part of a phase with a model trained on the rest of its past.

    part 0-3: that block of the past, from a model trained on the other blocks.
    part None: the later period, from a model trained on all of the past.
    """
    from tracer import gnn
    phase, part, settings, seed = job
    past, later = ((SPLIT.train, SPLIT.tune) if phase == "tune"
                   else (pd.concat([SPLIT.train, SPLIT.tune]), SPLIT.test))
    if part is not None:
        held_out = past["step"].isin(step_blocks(past["step"])[part])
        past, later = past[~held_out], past[held_out]
    scaler = gnn.fit_scaler(past)
    model = gnn.train(gnn.make_graph(past, EDGES, scaler), settings, settings["epochs"], seed)
    return pd.Series(gnn.predict(model, gnn.make_graph(later, EDGES, scaler)),
                     index=later["txId"].to_numpy())


def all_gnn_scores() -> dict:
    """Return GraphSAGE scores by (phase, seed), indexed by transaction."""
    settings = json.loads((ROOT / "results" / "graphsage.json").read_text())["settings"]
    parts = [*range(FOLDS), None]
    jobs = [("tune", part, settings, 0) for part in parts]
    jobs += [("test", part, settings, seed) for seed in SEEDS for part in parts]
    found = {}
    with ProcessPoolExecutor(3, initializer=start_gnn_worker) as pool:
        for (phase, part, _, seed), scores in zip(jobs, pool.map(gnn_scores, jobs)):
            found.setdefault((phase, seed), []).append(scores)
            print(f"GraphSAGE scores: {phase} seed {seed} part {part}", flush=True)
    return {key: pd.concat(scores) for key, scores in found.items()}


# --- XGBoost (these workers load XGBoost) ------------------------------------

def start_tree_worker(scores: dict) -> None:
    global TXS, OWN, EDGES, GNN
    TXS, EDGES, GNN = load_transactions(), pd.read_csv(RAW_DIR / "txs_edgelist.csv"), scores
    TXS = TXS.astype(dict.fromkeys(TXS.select_dtypes("float64").columns, "float32"))
    OWN = [c for c in own_features(TXS) if c not in NOT_FEATURES]


def features_for(version: tuple, phase: str, seed: int) -> pd.DataFrame:
    supplied, added = version
    parts = [TXS if supplied == "all" else TXS[NOT_FEATURES + OWN]]
    if "neighbours" in added:
        parts.append(neighbour_features(TXS, TXS[OWN], EDGES))
    if "shuffled neighbours" in added:
        parts.append(neighbour_features(TXS, TXS[OWN], rewire(EDGES, TXS, "shuffled", seed)))
    if "gnn" in added:
        parts.append(TXS["txId"].map(GNN[phase, seed]).rename("gnn_score"))
    return pd.concat(parts, axis=1)


def tune_trees(version: tuple) -> dict:
    from sklearn.model_selection import ParameterGrid

    from tracer.baselines import GRIDS, build
    split = split_by_time(features_for(version, "tune", 0))
    x, y = to_xy(labeled(split.train))
    x_tune, y_tune = to_xy(labeled(split.tune))
    best = {"tune_pr_auc": -1.0}
    for settings in ParameterGrid(GRIDS["xgboost"]):
        scores = build("xgboost", settings, 0, 4).fit(x, y).predict_proba(x_tune)[:, 1]
        value = metrics.pr_auc(y_tune.to_numpy(), scores)
        if value > best["tune_pr_auc"]:
            best = {"tune_pr_auc": value, "settings": settings,
                    "cutoff": metrics.best_f1_threshold(y_tune.to_numpy(), scores)}
    return best


def score_trees(job: tuple) -> np.ndarray:
    from tracer.baselines import build
    version, settings, seed = job
    split = split_by_time(features_for(version, "test", seed))
    x, y = to_xy(labeled(pd.concat([split.train, split.tune])))
    model = build("xgboost", settings, seed, 4).fit(x, y)
    return model.predict_proba(split.test.drop(columns=NOT_FEATURES))[:, 1]


def main() -> None:
    gnn = all_gnn_scores()
    with ProcessPoolExecutor(2, initializer=start_tree_worker, initargs=(gnn,)) as pool:
        best = dict(zip(VERSIONS, pool.map(tune_trees, VERSIONS)))
        for v, b in best.items():
            print(f"tuned {version_name(v)}: {b['settings']} PR-AUC {b['tune_pr_auc']:.3f}",
                  flush=True)
        jobs = [(v, best[v]["settings"], s) for v, s in product(VERSIONS, SEEDS)]
        flat = list(pool.map(score_trees, jobs))
    scores = {v: np.array([s for (w, _, _), s in zip(jobs, flat) if w == v]) for v in VERSIONS}

    test = split_by_time(load_transactions()).test
    own, own_n, own_s, all_, all_n, all_g, all_ng = VERSIONS
    pairs = [(own_n, own), (own_n, own_s), (all_, own), (all_n, all_), (all_g, all_), (all_ng, all_)]
    with ProcessPoolExecutor(4) as pool:
        tests = pool.map(evaluate, [test] * len(VERSIONS), [scores[v] for v in VERSIONS],
                         [best[v]["cutoff"] for v in VERSIONS])
        differences = pool.map(compare, [test] * len(pairs), [scores[a] for a, _ in pairs],
                               [scores[b] for _, b in pairs])
        output = {
            "versions": {version_name(v): {**best[v], "test": t} for v, t in zip(VERSIONS, tests)},
            "pr_auc_differences": {f"({version_name(a)}) - ({version_name(b)})": d
                                   for (a, b), d in zip(pairs, differences)},
        }

    (ROOT / "results" / "hybrid.json").write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(SCORES / "hybrid.npz", **{version_name(v): s for v, s in scores.items()})
    for name, v in output["versions"].items():
        t = v["test"]
        print(f"{name:26} PR-AUC {t['pr_auc']['mean']:.3f} {np.round(t['pr_auc']['ci95'], 3)}  "
              f"F1 {t['f1_at_0.5']['mean']:.3f}  P@100 {t['p_at_100_known_only']['mean']:.3f} "
              f"full {t['p_at_100_full_queue']['mean']:.3f}  "
              f"before {t['before_shutdown']['pr_auc']:.3f}  after {t['after_shutdown']['pr_auc']:.3f}")
    for name, d in output["pr_auc_differences"].items():
        print(f"{name:46} {d['mean']:+.3f} {np.round(d['ci95'], 3)}  "
              f"before {d['before_shutdown']:+.3f}  after {d['after_shutdown']:+.3f}")


if __name__ == "__main__":
    main()
