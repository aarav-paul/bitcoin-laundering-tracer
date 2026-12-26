"""Train and test the baseline models.

    uv run python -m tracer.baselines                 # all three
    uv run python -m tracer.baselines random_forest   # just one

For each model: pick settings and the F1 cutoff on steps 30-34, retrain on steps
1-34, then score steps 35-49. Metrics go to results/, test scores to data/scores/.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from tracer import metrics
from tracer.data import (
    ILLICIT, NOT_FEATURES, UNKNOWN, Split, check_no_future, labeled, load_transactions,
    split_by_time, to_xy,
)

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(5)
SHUTDOWN = 43  # the step when a dark market closed

GRIDS = {
    "logistic_regression": {"alpha": [100.0, 10.0, 1.0, 0.1, 0.01], "class_weight": [None, "balanced"]},
    "random_forest": {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 5]},
    "xgboost": {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.2]},
}


def build(name: str, settings: dict, seed: int, jobs: int):
    if name == "logistic_regression":
        # The imputer and scaler are inside the pipeline, so they only ever
        # learn from the rows passed to fit().
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=3000, **settings))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=jobs, **settings)
    return XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                         tree_method="hist", random_state=seed, n_jobs=jobs, **settings)


def tune(name: str, split: Split, jobs: int) -> tuple[dict, float, float]:
    """Return the settings with the best tuning PR-AUC, that PR-AUC and the F1 cutoff."""
    x, y = to_xy(labeled(split.train))
    x_tune, y_tune = to_xy(labeled(split.tune))
    best = (None, -1.0, 0.5)
    for settings in ParameterGrid(GRIDS[name]):
        scores = build(name, settings, 0, jobs).fit(x, y).predict_proba(x_tune)[:, 1]
        value = metrics.pr_auc(y_tune.to_numpy(), scores)
        if value > best[1]:
            best = (settings, value, metrics.best_f1_threshold(y_tune.to_numpy(), scores))
    return best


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


def score_test(name: str, settings: dict, split: Split, jobs: int) -> np.ndarray:
    """Retrain on train + tune once per seed, and score every test transaction."""
    past = pd.concat([split.train, split.tune])
    check_no_future(past, split.test)
    x, y = to_xy(labeled(past))
    x_test = split.test.drop(columns=NOT_FEATURES)
    seeds = [0] if name == "logistic_regression" else SEEDS  # it has no randomness
    return np.array([build(name, settings, seed, jobs).fit(x, y).predict_proba(x_test)[:, 1]
                     for seed in seeds])


def run(name: str, jobs: int) -> None:
    split = split_by_time(load_transactions())
    settings, tune_pr_auc, cutoff = tune(name, split, jobs)
    scores = score_test(name, settings, split, jobs)
    result = {"model": name, "settings": settings, "tune_pr_auc": tune_pr_auc,
              "cutoff": cutoff, "seeds": len(scores), "test": evaluate(split.test, scores, cutoff)}

    # Side check: same settings and cutoff, keeping incomplete transactions.
    everything = split_by_time(load_transactions(include_incomplete=True))
    result["test_with_incomplete"] = side_check(
        everything.test, score_test(name, settings, everything, jobs), cutoff)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    folder = ROOT / "data" / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    table = split.test[["txId", "step", "class"]].reset_index(drop=True)
    pd.concat([table, pd.DataFrame(scores.T).add_prefix("seed_")], axis=1).to_parquet(
        folder / f"{name}.parquet")

    print(f"{name}: settings {settings}, tune PR-AUC {tune_pr_auc:.3f}, cutoff {cutoff:.3f}")
    for key, v in result["test"].items():
        if "ci95" in v:
            print(f"  {key:22} {v['mean']:.3f}  [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
                  + (f"  ceiling {v['ceiling']:.3f}" if "ceiling" in v else
                     f"  seed std {v['seed_std']:.3f}"))
    for label, values in {"before shutdown": result["test"]["before_shutdown"],
                          "after shutdown": result["test"]["after_shutdown"],
                          "with incomplete": result["test_with_incomplete"]}.items():
        print(f"  {label}: " + ", ".join(f"{k} {v:.3g}" for k, v in values.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test the baseline models.")
    parser.add_argument("models", nargs="*", help=f"any of {', '.join(GRIDS)}; default all")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="CPU threads to use")
    args = parser.parse_args()
    if unknown := set(args.models) - set(GRIDS):
        parser.error(f"unknown model: {', '.join(sorted(unknown))}")
    for name in args.models or GRIDS:
        run(name, args.jobs)


if __name__ == "__main__":
    main()
