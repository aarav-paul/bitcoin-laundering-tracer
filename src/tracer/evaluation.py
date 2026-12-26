"""Score, save and print test results the same way for every model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracer import metrics
from tracer.data import ILLICIT, UNKNOWN

ROOT = Path(__file__).resolve().parents[2]
SHUTDOWN = 43  # the step when a dark market closed


def side_check(test: pd.DataFrame, scores: np.ndarray, cutoff: float) -> dict:
    """Mean pooled metrics over seeds, without intervals."""
    known = (test["class"] != UNKNOWN).to_numpy()
    y = (test["class"] == ILLICIT).to_numpy().astype(int)[known]
    s = scores[:, known]
    return {
        "illicit": int(y.sum()), "licit": int((y == 0).sum()),
        "pr_auc": float(np.mean([metrics.pr_auc(y, one) for one in s])),
        "f1_at_0.5": float(np.mean([metrics.f1(y, one >= 0.5) for one in s])),
        "f1_at_tuned_cutoff": float(np.mean([metrics.f1(y, one >= cutoff) for one in s])),
        "recall_at_tuned_cutoff": float(np.mean([(one[y == 1] >= cutoff).mean() for one in s])),
    }


def evaluate(test: pd.DataFrame, scores: np.ndarray, cutoff: float) -> dict:
    """Score one or more seeds. `scores` has a row per seed and a column per test row."""
    classes, steps = test["class"].to_numpy(), test["step"].to_numpy()
    known = classes != UNKNOWN
    hits = (classes == ILLICIT).astype(int)
    y, s, k_steps = hits[known], scores[:, known], steps[known]

    def mean_over_seeds(metric):
        return lambda rows: float(np.mean([metric(y[rows], one[rows]) for one in s]))

    pooled = {
        "pr_auc": metrics.pr_auc,
        "f1_at_0.5": lambda y, s: metrics.f1(y, s >= 0.5),
        "f1_at_tuned_cutoff": lambda y, s: metrics.f1(y, s >= cutoff),
    }
    result = {}
    for name, metric in pooled.items():
        each = [metric(y, one) for one in s]
        result[name] = {
            "mean": float(np.mean(each)), "seed_std": float(np.std(each)),
            "ci95": metrics.bootstrap_steps(k_steps, mean_over_seeds(metric), rounds=300),
        }

    # Known-only ranks labeled transactions. The full queue also ranks unknown
    # ones and counts them as misses, so its precision is a lower bound.
    for name, mask in {"known_only": known, "full_queue": np.ones_like(known)}.items():
        tables = [metrics.per_step(steps[mask], hits[mask], one[mask]) for one in scores]
        table = sum(tables) / len(tables)
        values = table["p_at_100"].to_numpy()
        result[f"p_at_100_{name}"] = {
            "mean": float(values.mean()), "ceiling": float(table["ceiling"].mean()),
            "ci95": metrics.bootstrap_steps(np.arange(len(values)), lambda r: values[r].mean()),
        }
        result[f"per_step_{name}"] = table.round(4).to_dict("index")
    result["f1_per_step"] = {
        int(t): float(np.mean([metrics.f1(y[k_steps == t], one[k_steps == t] >= cutoff)
                               for one in s])) for t in np.unique(k_steps)
    }
    before = (test["step"] < SHUTDOWN).to_numpy()
    result["before_shutdown"] = side_check(test[before], scores[:, before], cutoff)
    result["after_shutdown"] = side_check(test[~before], scores[:, ~before], cutoff)
    return result


def compare(test: pd.DataFrame, a: np.ndarray, b: np.ndarray, rounds: int = 1000) -> dict:
    """PR-AUC of a minus b, with an interval over both time steps and seeds."""
    known = (test["class"] != UNKNOWN).to_numpy()
    y = (test["class"] == ILLICIT).to_numpy().astype(int)[known]
    steps = test["step"].to_numpy()[known]
    a, b = a[:, known], b[:, known]
    rng = np.random.default_rng(0)

    def difference(rows, seeds):
        return float(np.mean([metrics.pr_auc(y[rows], a[s][rows])
                              - metrics.pr_auc(y[rows], b[s][rows]) for s in seeds]))

    everyone = np.arange(len(a))
    return {
        "mean": difference(np.arange(len(y)), everyone),
        "ci95": metrics.bootstrap_steps(
            steps, lambda rows: difference(rows, rng.choice(everyone, len(everyone))), rounds),
        "before_shutdown": difference(np.flatnonzero(steps < SHUTDOWN), everyone),
        "after_shutdown": difference(np.flatnonzero(steps >= SHUTDOWN), everyone),
    }


def save(result: dict, test: pd.DataFrame, scores: np.ndarray) -> None:
    """Write metrics to results/ and test scores to data/scores/, and print a summary."""
    name = result["model"]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    folder = ROOT / "data" / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    table = test[["txId", "step", "class"]].reset_index(drop=True)
    pd.concat([table, pd.DataFrame(scores.T).add_prefix("seed_")], axis=1).to_parquet(
        folder / f"{name}.parquet")

    print(f"{name}: settings {result['settings']}, "
          f"tune PR-AUC {result['tune_pr_auc']:.3f}, cutoff {result['cutoff']:.3f}")
    for key, v in result["test"].items():
        if "ci95" in v:
            print(f"  {key:22} {v['mean']:.3f}  [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
                  + (f"  ceiling {v['ceiling']:.3f}" if "ceiling" in v else
                     f"  seed std {v['seed_std']:.3f}"))
    groups = {"before shutdown": result["test"]["before_shutdown"],
              "after shutdown": result["test"]["after_shutdown"]}
    if "test_with_incomplete" in result:
        groups["with incomplete"] = result["test_with_incomplete"]
    for label, values in groups.items():
        print(f"  {label}: " + ", ".join(f"{k} {v:.3g}" for k, v in values.items()))
