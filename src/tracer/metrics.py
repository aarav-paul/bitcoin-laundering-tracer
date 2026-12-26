"""Scores for ranking suspicious transactions.

`y` is 1 for illicit and 0 for licit. `scores` are higher for more suspicious.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

TOP_K = 100


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Return the cutoff with the highest F1. Use on tuning data, never on test."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])  # the last point has no threshold


def precision_at_k(hits: np.ndarray, scores: np.ndarray, k: int = TOP_K) -> float:
    """Share of the k highest-scored rows that are hits."""
    top = np.argsort(-scores, kind="stable")[:k]
    return float(hits[top].sum() / k)


def per_step(steps: np.ndarray, hits: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Precision@100 for each step, beside the best value a perfect model could get."""
    rows = {}
    for step in np.unique(steps):
        here = steps == step
        rows[int(step)] = {
            "illicit": int(hits[here].sum()),
            "p_at_100": precision_at_k(hits[here], scores[here]),
            "ceiling": min(int(hits[here].sum()), TOP_K) / TOP_K,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def f1_from_counts(tp: float, fp: float, fn: float) -> float:
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def f1(y: np.ndarray, flagged: np.ndarray) -> float:
    return f1_from_counts((flagged & (y == 1)).sum(), (flagged & (y == 0)).sum(),
                          (~flagged & (y == 1)).sum())


def bootstrap_steps(steps: np.ndarray, metric, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% interval for metric(row_indices), resampling whole time steps.

    Transactions in one step are related, so resampling them one by one would
    make the interval look tighter than it is.
    """
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(steps == s) for s in np.unique(steps)]
    values = [
        metric(np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))]))
        for _ in range(rounds)
    ]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def pr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(y, scores))
