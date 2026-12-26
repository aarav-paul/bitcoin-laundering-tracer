import numpy as np
import pytest
from sklearn.metrics import f1_score

from tracer import metrics


def test_precision_at_k_uses_the_highest_scores():
    hits = np.array([1, 0, 1, 0])
    assert metrics.precision_at_k(hits, np.array([0.9, 0.8, 0.1, 0.2]), k=2) == 0.5
    assert metrics.precision_at_k(hits, np.array([0.9, 0.1, 0.8, 0.2]), k=2) == 1.0


def test_perfect_ranking_reaches_the_ceiling():
    steps = np.repeat([1, 2], 200)
    hits = np.concatenate([np.arange(200) < 5, np.arange(200) < 150]).astype(int)
    table = metrics.per_step(steps, hits, hits.astype(float))
    assert table["p_at_100"].tolist() == table["ceiling"].tolist() == [0.05, 1.0]


def test_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y, flagged = rng.integers(2, size=200), rng.random(200) > 0.6
    assert metrics.f1(y, flagged) == pytest.approx(f1_score(y, flagged))
    assert metrics.f1(np.array([1, 0]), np.array([False, False])) == 0


def test_best_threshold_separates_clean_data():
    y, scores = np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.35, 0.9])
    assert metrics.f1(y, scores >= metrics.best_f1_threshold(y, scores)) == 1


def test_bootstrap_resamples_whole_steps():
    steps = np.repeat([1, 2, 3], 10)
    seen = []
    metrics.bootstrap_steps(steps, lambda rows: seen.append(len(rows)) or 0.0, rounds=20)
    assert set(seen) == {30}
