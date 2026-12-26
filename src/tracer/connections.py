"""Does the transaction graph help? Compare real, shuffled and no connections.

    uv run python -m tracer.connections

The model, protocol and seeds are the same each time; only the connections
change. Each version gets its own tuning, so none is stuck with settings that
suit another. Everything is run with all features, and again with "own" features
only, because some supplied features already summarize a transaction's neighbours.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterGrid

from tracer import gnn
from tracer.data import load_transactions, split_by_time
from tracer.download import RAW_DIR
from tracer.evaluation import ROOT, compare, evaluate
from tracer.links import own_features, rewire

FEATURES = ["all", "own"]
CONNECTIONS = ["real", "shuffled", "none"]
GRID = {"hidden": [128], "layers": [2, 3], "illicit_weight": [1.0, 5.0]}


def start_worker(threads: int) -> None:
    global TXS, EDGES
    torch.set_num_threads(threads)
    TXS = load_transactions()
    floats = TXS.select_dtypes("float64").columns
    TXS = TXS.astype(dict.fromkeys(floats, "float32"))  # halves the memory needed
    EDGES = pd.read_csv(RAW_DIR / "txs_edgelist.csv")


def prepare(features: str, kind: str, seed: int):
    txs = TXS if features == "all" else own_features(TXS)
    return split_by_time(txs), rewire(EDGES, txs, kind, seed)


def tune_one(job: tuple) -> dict:
    features, kind, settings = job
    split, edges = prepare(features, kind, seed=0)
    return gnn.tune_on(split, edges, settings)


def score_seed(job: tuple) -> np.ndarray:
    features, kind, settings, seed = job
    split, edges = prepare(features, kind, seed)
    return gnn.score_on(pd.concat([split.train, split.tune]), split.test, edges, settings, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare real, shuffled and no connections.")
    parser.add_argument("--workers", type=int, default=3, help="models to train at once")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per model")
    args = parser.parse_args()
    versions = list(product(FEATURES, CONNECTIONS))

    with ProcessPoolExecutor(args.workers, initializer=start_worker,
                             initargs=(args.threads,)) as pool:
        jobs = [(*v, settings) for v in versions for settings in ParameterGrid(GRID)]
        best = {}
        for (features, kind, _), tried in zip(jobs, pool.map(tune_one, jobs)):
            print(f"tuning {features}/{kind}: {tried['settings']} "
                  f"PR-AUC {tried['tune_pr_auc']:.3f}", flush=True)
            if tried["tune_pr_auc"] > best.get((features, kind), {"tune_pr_auc": -1})["tune_pr_auc"]:
                best[features, kind] = tried

        jobs = [(*v, best[v]["settings"], seed) for v in versions for seed in gnn.SEEDS]
        scores = {v: [] for v in versions}
        for (features, kind, _, seed), result in zip(jobs, pool.map(score_seed, jobs)):
            scores[features, kind].append(result)
            print(f"scored {features}/{kind} seed {seed}", flush=True)
        scores = {v: np.array(s) for v, s in scores.items()}

        test = split_by_time(load_transactions()).test
        tests = pool.map(evaluate, [test] * len(versions), [scores[v] for v in versions],
                         [best[v]["cutoff"] for v in versions])
        output = {"versions": {f"{f}/{k}": {**best[f, k], "test": t}
                               for (f, k), t in zip(versions, tests)}}
        pairs = [(f, a, b) for f in FEATURES
                 for a, b in (("real", "none"), ("real", "shuffled"), ("shuffled", "none"))]
        output["pr_auc_differences"] = dict(zip(
            (f"{f}: {a} - {b}" for f, a, b in pairs),
            pool.map(compare, [test] * len(pairs), [scores[f, a] for f, a, _ in pairs],
                     [scores[f, b] for f, _, b in pairs])))

    (ROOT / "results" / "connections.json").write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(ROOT / "data" / "scores" / "connections.npz",
                        **{f"{f}_{k}": s for (f, k), s in scores.items()})
    for name, v in output["versions"].items():
        t = v["test"]
        print(f"{name:13} PR-AUC {t['pr_auc']['mean']:.3f} {np.round(t['pr_auc']['ci95'], 3)} "
              f"seed std {t['pr_auc']['seed_std']:.3f}  F1 {t['f1_at_0.5']['mean']:.3f}  "
              f"before {t['before_shutdown']['pr_auc']:.3f}  after {t['after_shutdown']['pr_auc']:.3f}")
    for name, d in output["pr_auc_differences"].items():
        print(f"{name:24} {d['mean']:+.3f} {np.round(d['ci95'], 3)}  "
              f"before {d['before_shutdown']:+.3f}  after {d['after_shutdown']:+.3f}")


if __name__ == "__main__":
    main()
