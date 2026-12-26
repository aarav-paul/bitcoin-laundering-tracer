"""Train and test the baseline models.

    uv run python -m tracer.baselines                 # all three
    uv run python -m tracer.baselines random_forest   # just one

For each model: pick settings and the F1 cutoff on steps 30-34, retrain on steps
1-34, then score steps 35-49. Metrics go to results/, test scores to data/scores/.
"""

import argparse
import os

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
    NOT_FEATURES, Split, check_no_future, labeled, load_transactions, split_by_time, to_xy,
)
from tracer.evaluation import evaluate, save, side_check

SEEDS = range(5)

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

    save(result, split.test, scores)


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
