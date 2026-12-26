import pandas as pd

from tracer.explore import labels_per_step


def test_precision_ceiling_depends_on_illicit_count():
    txs = pd.DataFrame({
        "step": [1] * 3 + [2] * 150,
        "class": [1, 2, 3] + [1] * 150,
    })
    counts = labels_per_step(txs)
    assert counts.loc[1, ["illicit", "licit", "unknown"]].tolist() == [1, 1, 1]
    assert counts["max_p_at_100"].tolist() == [0.01, 1.0]
