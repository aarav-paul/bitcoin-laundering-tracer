"""Does retraining recover performance after step 43, and how late can labels be?

    uv run python -m tracer.retraining      # run tracer.drift first

Steps 35-49 are replayed in order. Every policy starts with the same model,
trained on steps 1-34. Before each step it may retrain, using all labels that
have arrived. With a delay of N, the labels of step S are usable from step
S + 1 + N onwards.

- never:         keep the first model
- every step:    retrain before every step
- every 4 steps: retrain on a fixed schedule, about every two months
- alarm:         retrain when the newest labeled step shows the deployed model
                 missed more illicit transactions than the drift alarm allows
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from tracer import metrics
from tracer.baselines import build
from tracer.data import (
    ILLICIT, NOT_FEATURES, TUNE_END, UNKNOWN, check_no_future, labeled, load_transactions, to_xy,
)
from tracer.drift import SEEDS, held_out_scores
from tracer.evaluation import ROOT, SHUTDOWN

LAST = 49
STEPS = range(TUNE_END + 1, LAST + 1)
POLICIES = {"never": None, "every step": 1, "every 4 steps": 4, "alarm": None}
DELAYS = [0, 1, 2, 4]


def choose_models(policy: str, delay: int, missed_too_many) -> dict[int, int]:
    """Return, for each step, the last step its model was trained on.

    `missed_too_many(trained_to, step)` says whether that model sets off the
    alarm on that step. It is only asked about steps whose labels have arrived.
    """
    trained_to, used = TUNE_END, {}
    for step in STEPS:
        newest_labels = step - 1 - delay
        if policy == "alarm":
            retrain = newest_labels in used and missed_too_many(used[newest_labels], newest_labels)
        else:
            every = POLICIES[policy]
            retrain = every is not None and (step - STEPS[0]) % every == 0
        if retrain:
            trained_to = max(trained_to, newest_labels)
        used[step] = trained_to
    return used


def start_worker() -> None:
    global TXS
    TXS = load_transactions()


def fit_model(job: tuple) -> tuple[float, np.ndarray]:
    """Train on steps up to `trained_to`. Return its cutoff and scores for steps 35-49."""
    trained_to, settings, seed = job
    past, test = TXS[TXS["step"] <= trained_to], TXS[TXS["step"] > TUNE_END]
    later = (test["step"] > trained_to).to_numpy()
    check_no_future(past, test[later])

    held_out = held_out_scores(past, settings, seed, 3)
    known = (past["class"] != UNKNOWN).to_numpy()
    cutoff = metrics.best_f1_threshold(
        (past["class"] == ILLICIT).to_numpy()[known].astype(int), held_out[known])
    model = build("xgboost", settings, seed, 3).fit(*to_xy(labeled(past)))
    scores = np.full(len(test), np.nan)  # stays empty for steps the model has seen
    scores[later] = model.predict_proba(test[later].drop(columns=NOT_FEATURES))[:, 1]
    return cutoff, scores


def replay(test: pd.DataFrame, models: dict, used: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return each transaction's score, and whether it was flagged, under one policy."""
    scores, flagged = np.full(len(test), np.nan), np.zeros(len(test), dtype=bool)
    for step, trained_to in used.items():
        here = (test["step"] == step).to_numpy()
        cutoff, all_scores = models[trained_to]
        scores[here] = all_scores[here]
        flagged[here] = scores[here] >= cutoff
    if np.isnan(scores).any():
        raise ValueError("a model was used on a step it was trained on")
    return scores, flagged


def measure(test: pd.DataFrame, runs: list, rows: np.ndarray, seeds=None) -> dict:
    """Average the metrics over seeds, on labeled transactions in `rows`."""
    y = (test["class"] == ILLICIT).to_numpy().astype(int)[rows]
    found = []
    for i in range(len(runs)) if seeds is None else seeds:
        scores, flagged = runs[i][0][rows], runs[i][1][rows]
        hits = (flagged & (y == 1)).sum()
        found.append({"pr_auc": metrics.pr_auc(y, scores), "caught": hits / y.sum(),
                      "precision": hits / max(flagged.sum(), 1)})
    return {k: float(np.mean([f[k] for f in found])) for k in found[0]}


def improvement(test: pd.DataFrame, runs: list, base: list, rows: np.ndarray, metric: str) -> dict:
    """Metric of a policy minus never retraining, with a 95% interval."""
    rng = np.random.default_rng(0)
    steps = test["step"].to_numpy()[rows]

    def difference(chosen, seeds=None):
        return (measure(test, runs, rows[chosen], seeds)[metric]
                - measure(test, base, rows[chosen], seeds)[metric])

    return {"mean": difference(np.arange(len(rows))),
            "ci95": metrics.bootstrap_steps(
                steps, lambda c: difference(c, rng.integers(len(runs), size=len(runs))), 500)}


def main() -> None:
    settings = json.loads((ROOT / "results" / "xgboost.json").read_text())["settings"]
    drift = json.loads((ROOT / "results" / "drift.json").read_text())["seeds"]
    jobs = [(end, settings, seed) for seed in SEEDS for end in range(TUNE_END, LAST)]
    with ProcessPoolExecutor(3, initializer=start_worker) as pool:
        fitted = {(j[2], j[0]): f for j, f in zip(jobs, pool.map(fit_model, jobs))}

    txs = load_transactions()
    test = txs[txs["step"] > TUNE_END][NOT_FEATURES].reset_index(drop=True)
    illicit, steps = (test["class"] == ILLICIT).to_numpy(), test["step"].to_numpy()
    known = (test["class"] != UNKNOWN).to_numpy()
    before = np.flatnonzero(known & (steps < SHUTDOWN))
    after = np.flatnonzero(known & (steps >= SHUTDOWN))

    runs, used_models = {}, {}
    for policy, delay in product(POLICIES, DELAYS):
        for seed in SEEDS:
            models = {end: fitted[seed, end] for end in range(TUNE_END, LAST)}
            limit = drift[str(seed)]["limits"]["missed"]

            def missed_too_many(trained_to, step):
                cutoff, scores = models[trained_to]
                caught = scores[illicit & (steps == step)] >= cutoff
                return ((~caught).sum() + 1) / (len(caught) + 2) > limit  # as in tracer.drift

            used = choose_models(policy, delay, missed_too_many)
            runs.setdefault((policy, delay), []).append(replay(test, models, used))
            used_models.setdefault((policy, delay), []).append(used)

    base = runs["never", 0]
    normal, broken = measure(test, base, before)["caught"], measure(test, base, after)["caught"]
    output = {}
    for (policy, delay), group in runs.items():
        if policy == "never" and delay:
            continue  # the delay makes no difference without retraining
        now = measure(test, group, after)
        result = {
            "before": measure(test, group, before), "after": now,
            "recovered": (now["caught"] - broken) / (normal - broken),
            "caught_per_step": {int(s): measure(test, group, after[steps[after] == s])["caught"]
                                for s in np.unique(steps[after])},
            "retrains": float(np.mean([len(set(u.values())) - 1 for u in used_models[policy, delay]])),
            "models": [{str(k): v for k, v in u.items()} for u in used_models[policy, delay]],
        }
        if policy != "never":
            for metric in ("pr_auc", "caught"):
                result[f"{metric}_gain"] = improvement(test, group, base, after, metric)
        output[f"{policy}, delay {delay}"] = result
        gains = " ".join(f"{m} gain {result[f'{m}_gain']['mean']:+.3f} "
                         f"{np.round(result[f'{m}_gain']['ci95'], 3)}"
                         for m in ("pr_auc", "caught") if policy != "never")
        print(f"{policy + ', delay ' + str(delay):24} retrains {result['retrains']:4.1f}  "
              f"before {result['before']['caught']:.3f}  after: caught {now['caught']:.3f} "
              f"precision {now['precision']:.3f} PR-AUC {now['pr_auc']:.3f} "
              f"recovered {result['recovered']:.1%}  {gains}", flush=True)
        print("   caught per step", {s: round(c, 2) for s, c in result["caught_per_step"].items()})
    (ROOT / "results" / "retraining.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
