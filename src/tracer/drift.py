"""Raise an alarm when the model should no longer be trusted.

    uv run python -m tracer.drift

A model trained up to some step watches the steps after it. Each new step is
compared with the training period using four signals:

- input_shift:  how different the features look (no labels needed)
- score_shift:  how different the model's scores look (no labels needed)
- alert_change: how much the share of flagged transactions moved (no labels needed)
- missed:       share of confirmed illicit transactions not flagged (needs labels)

An alarm fires when a signal is higher than it ever was in a rehearsal on steps
15-34. The rehearsal follows the same procedure with earlier models, so the
limits never use the test period. With 20 rehearsal steps, a signal that behaves
as before has about a 1 in 21 chance of a false alarm at each step.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from tracer import metrics
from tracer.baselines import build
from tracer.data import (
    ILLICIT, LICIT, NOT_FEATURES, check_no_future, labeled, load_transactions, to_xy,
)
from tracer.evaluation import ROOT, SHUTDOWN

SEEDS = range(5)
FOLDS = 4
REHEARSALS = [(14, 24), (24, 34)]  # (last training step, last step watched)
LIVE = (34, 49)
SIGNALS = ["input_shift", "score_shift", "alert_change", "missed"]
SAMPLE = 20_000  # training rows used to compare feature distributions


def ks(a: np.ndarray, b: np.ndarray) -> float:
    """Largest gap between two distributions: 0 means identical, 1 means no overlap.

    Missing values are ignored.
    """
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    return float(ks_2samp(a, b, method="asymp").statistic)


def held_out_scores(past: pd.DataFrame, settings: dict, seed: int, jobs: int) -> np.ndarray:
    """Score each training row with a model that never saw its time step.

    A model's scores on its own training rows are unrealistically confident, so
    they are no guide to how its scores on new data should look.
    """
    scores = np.full(len(past), np.nan)
    for block in np.array_split(np.unique(past["step"]), FOLDS):
        out = past["step"].isin(block).to_numpy()
        model = build("xgboost", settings, seed, jobs).fit(*to_xy(labeled(past[~out])))
        scores[out] = model.predict_proba(past[out].drop(columns=NOT_FEATURES))[:, 1]
    return scores


def step_signals(now: pd.DataFrame, scores: np.ndarray, past_sample: pd.DataFrame,
                 past_scores: np.ndarray, cutoff: float) -> dict:
    """Compare one new step with the training period."""
    features = [c for c in now if c not in NOT_FEATURES]
    alerts, usual = (scores >= cutoff).mean(), (past_scores >= cutoff).mean()
    caught = scores[(now["class"] == ILLICIT).to_numpy()] >= cutoff
    return {
        "input_shift": float(np.mean([ks(now[c].to_numpy(), past_sample[c].to_numpy())
                                      for c in features])),
        "score_shift": ks(scores, past_scores),
        # The 0.001 stops a step with almost no alerts from producing infinity.
        "alert_change": float(abs(np.log((alerts + 0.001) / (usual + 0.001)))),
        # Adding one hit and one miss keeps steps with few cases from being extreme.
        "missed": float(((~caught).sum() + 1) / (len(caught) + 2)),
        "alert_share": float(alerts), "illicit": len(caught), "caught": int(caught.sum()),
    }


def watch(txs: pd.DataFrame, trained_to: int, until: int, settings: dict,
          seed: int = 0, jobs: int = 4) -> pd.DataFrame:
    """Train up to `trained_to`, then measure the signals for each later step."""
    past = txs[txs["step"] <= trained_to]
    later = txs[(txs["step"] > trained_to) & (txs["step"] <= until)]
    check_no_future(past, later)

    past_scores = held_out_scores(past, settings, seed, jobs)
    known = past["class"].isin([ILLICIT, LICIT]).to_numpy()
    cutoff = metrics.best_f1_threshold(
        (past["class"] == ILLICIT).to_numpy()[known].astype(int), past_scores[known])
    model = build("xgboost", settings, seed, jobs).fit(*to_xy(labeled(past)))
    sample = past.sample(min(SAMPLE, len(past)), random_state=0)
    return pd.DataFrame({
        int(step): step_signals(
            now, model.predict_proba(now.drop(columns=NOT_FEATURES))[:, 1],
            sample, past_scores, cutoff)
        for step, now in later.groupby("step")
    }).T


def alarms(rehearsal: pd.DataFrame, live: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Return each signal's limit, and which live steps go above it."""
    limits = rehearsal[SIGNALS].max()
    return limits, live[SIGNALS] > limits


def summarize(fired: pd.Series) -> dict:
    """Split alarms into false ones before the shutdown and the first one after it."""
    steps = fired.index[fired]
    after = steps[steps >= SHUTDOWN]
    return {"false_alarms": [int(s) for s in steps[steps < SHUTDOWN]],
            "first_alarm": int(after[0]) if len(after) else None,
            "alarms_after": len(after)}


def start_worker() -> None:
    global TXS
    TXS = load_transactions()


def run_period(job: tuple) -> pd.DataFrame:
    (trained_to, until), settings, seed = job
    return watch(TXS, trained_to, until, settings, seed)


def main() -> None:
    settings = json.loads((ROOT / "results" / "xgboost.json").read_text())["settings"]
    jobs = [(period, settings, seed) for seed, period in product(SEEDS, [*REHEARSALS, LIVE])]
    with ProcessPoolExecutor(2, initializer=start_worker) as pool:
        tables = dict(zip([(j[2], j[0]) for j in jobs], pool.map(run_period, jobs)))

    output = {"rehearsals": REHEARSALS, "live": LIVE, "seeds": {}}
    for seed in SEEDS:
        rehearsal = pd.concat([tables[seed, p] for p in REHEARSALS])
        live = tables[seed, LIVE]
        limits, fired = alarms(rehearsal, live)
        output["seeds"][seed] = {
            "limits": limits.to_dict(), "rehearsal": rehearsal.to_dict("index"),
            "live": live.to_dict("index"), "alarms": {s: summarize(fired[s]) for s in SIGNALS},
        }
        if seed == 0:
            print("Rehearsal\n", rehearsal.round(3).to_string())
            print("Limits\n", limits.round(3).to_string())
            print("Live\n", live.round(3).to_string())
        print(f"seed {seed}:", output["seeds"][seed]["alarms"])
    (ROOT / "results" / "drift.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
