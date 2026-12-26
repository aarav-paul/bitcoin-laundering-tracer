"""Is the model recognizing senders instead of laundering behaviour?

    uv run python -m tracer.senders     # run tracer.baselines first

Labels reflect who sent the money, so a model could score well by memorizing
senders. Two checks:

1. Memorization, in steps 1-34: score held-out transactions when their sender may
   also appear in training (random folds) and when it never does (sender folds).
2. Test period, steps 35-49: score only transactions from senders not seen before.

A "sender" is a group of wallets linked by being spent from together in one
transaction, which usually means one owner. The grouping uses all 49 steps. It
only decides which transactions to compare and is never given to a model.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from tracer import metrics
from tracer.baselines import build
from tracer.data import ILLICIT, TUNE_END, UNKNOWN, labeled, load_transactions, to_xy
from tracer.download import RAW_DIR
from tracer.evaluation import ROOT

MODELS = ["random_forest", "xgboost"]
REPEATS = range(3)
FOLDS = 5


def sender_groups(txs: pd.DataFrame, senders: pd.DataFrame) -> np.ndarray:
    """Return a sender number for each transaction.

    Two transactions share a number if they share an input wallet, directly or
    through a chain of other transactions.
    """
    row = pd.Series(np.arange(len(txs)), index=txs["txId"].to_numpy())
    links = senders[senders["txId"].isin(row.index)]
    tx = links["txId"].map(row).to_numpy()
    wallet, names = pd.factorize(links["input_address"])
    if len(np.unique(tx)) != len(txs):
        raise ValueError("a transaction has no sender wallet")
    size = len(txs) + len(names)
    graph = sparse.coo_matrix((np.ones(len(tx)), (tx, len(txs) + wallet)), shape=(size, size))
    return connected_components(graph, directed=False)[1][: len(txs)]


def start_worker() -> None:
    global PAST, GROUPS
    txs = load_transactions()
    groups = sender_groups(txs, pd.read_csv(RAW_DIR / "AddrTx_edgelist.csv"))
    keep = ((txs["step"] <= TUNE_END) & (txs["class"] != UNKNOWN)).to_numpy()
    PAST, GROUPS = txs[keep], groups[keep]


def held_out(job: tuple) -> np.ndarray:
    """Score every labeled transaction in steps 1-34 with a model not trained on it."""
    name, settings, kind, repeat = job
    x, y = to_xy(PAST)
    folds = (StratifiedGroupKFold if kind == "sender" else StratifiedKFold)(
        FOLDS, shuffle=True, random_state=repeat).split(x, y, GROUPS)
    scores = np.empty(len(x))
    for train, test in folds:
        if kind == "sender" and np.isin(GROUPS[test], GROUPS[train]).any():
            raise ValueError("a sender is in both training and test")
        model = build(name, settings, repeat, 3).fit(x.iloc[train], y.iloc[train])
        scores[test] = model.predict_proba(x.iloc[test])[:, 1]
    return scores


def memorization(steps: np.ndarray, y: np.ndarray, random: list, sender: list,
                 largest: np.ndarray) -> dict:
    """PR-AUC for each kind of fold, and the drop when senders are unseen.

    `largest` marks the transactions of the biggest illicit sender. The result is
    repeated without them, to show whether one sender explains the drop.
    """
    def mean(scores, rows):
        return float(np.mean([metrics.pr_auc(y[rows], s[rows]) for s in scores]))

    def summary(rows):
        return {
            "sender_may_be_seen": mean(random, rows), "sender_unseen": mean(sender, rows),
            "drop": mean(random, rows) - mean(sender, rows),
            "drop_ci95": metrics.bootstrap_steps(
                steps[rows], lambda r: mean(random, rows[r]) - mean(sender, rows[r]), 300),
        }

    return {"everyone": summary(np.arange(len(y))),
            "without_largest_sender": summary(np.flatnonzero(~largest))}


def unseen_in_test(test: pd.DataFrame, seen: np.ndarray, scores: np.ndarray, cutoff: float) -> dict:
    """Compare all labeled test transactions with those from unseen senders only.

    Leaving out seen senders removes mostly licit transactions, which raises
    PR-AUC by itself. The control removes the same number of illicit and licit
    transactions at random instead.
    """
    known = (test["class"] != UNKNOWN).to_numpy()
    y = (test["class"] == ILLICIT).to_numpy().astype(int)[known]
    seen, scores, steps = seen[known], scores[:, known], test["step"].to_numpy()[known]
    rng = np.random.default_rng(0)

    def control_rows():
        return np.concatenate([rng.choice(np.flatnonzero(y == c), ((y == c) & ~seen).sum(),
                                          replace=False) for c in (0, 1)])

    def mean(rows):
        return float(np.mean([metrics.pr_auc(y[rows], s[rows]) for s in scores]))

    def false_alarm_rate(rows):
        return float((scores[:, rows] >= cutoff).mean())

    unseen = np.flatnonzero(~seen)
    return {
        "pr_auc_all": mean(np.arange(len(y))), "pr_auc_unseen": mean(unseen),
        "pr_auc_unseen_ci95": metrics.bootstrap_steps(steps[unseen], lambda r: mean(unseen[r]), 500),
        "pr_auc_control": float(np.mean([mean(control_rows()) for _ in range(20)])),
        "licit_flagged_seen": false_alarm_rate((y == 0) & seen),
        "licit_flagged_unseen": false_alarm_rate((y == 0) & ~seen),
    }


def main() -> None:
    saved = {m: json.loads((ROOT / "results" / f"{m}.json").read_text()) for m in MODELS}
    jobs = [(m, saved[m]["settings"], kind, r)
            for m, kind, r in product(MODELS, ["random", "sender"], REPEATS)]
    with ProcessPoolExecutor(3, initializer=start_worker) as pool:
        found = pool.map(held_out, jobs)
        folds = {}
        for (m, _, kind, _), scores in zip(jobs, found):
            folds.setdefault((m, kind), []).append(scores)

    txs = load_transactions()
    groups = sender_groups(txs, pd.read_csv(RAW_DIR / "AddrTx_edgelist.csv"))
    early = (txs["step"] <= TUNE_END).to_numpy()
    seen = np.isin(groups[~early], groups[early])
    past, test = labeled(txs[early]), txs[~early]
    counts = {name: {"transactions": int(rows.sum()), "seen_sender": int((rows & seen).sum())}
              for name, rows in {
                  "illicit": (test["class"] == ILLICIT).to_numpy(),
                  "licit": (~test["class"].isin([ILLICIT, UNKNOWN])).to_numpy()}.items()}
    names, sizes = np.unique(groups[early & (txs["class"] == ILLICIT).to_numpy()],
                             return_counts=True)
    largest = groups[early & (txs["class"] != UNKNOWN).to_numpy()] == names[np.argmax(sizes)]
    sizes = np.sort(sizes)[::-1]
    output = {
        "test_counts": counts,
        "illicit_senders_in_past": {"senders": len(sizes), "transactions": int(sizes.sum()),
                                    "largest": sizes[:5].tolist()},
        "memorization": {}, "test": {},
    }
    print(json.dumps({k: output[k] for k in ("test_counts", "illicit_senders_in_past")}))

    y = (past["class"] == ILLICIT).to_numpy().astype(int)
    for m in MODELS:
        output["memorization"][m] = memorization(
            past["step"].to_numpy(), y, folds[m, "random"], folds[m, "sender"],
            largest)
        table = pd.read_parquet(ROOT / "data" / "scores" / f"{m}.parquet")
        if not (table["txId"].to_numpy() == test["txId"].to_numpy()).all():
            raise ValueError("saved scores do not line up with the test transactions")
        output["test"][m] = unseen_in_test(
            test, seen, table.filter(like="seed_").to_numpy().T, saved[m]["cutoff"])
        print(m, json.dumps({"memorization": output["memorization"][m],
                             "test": output["test"][m]}, indent=1))
    (ROOT / "results" / "senders.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
