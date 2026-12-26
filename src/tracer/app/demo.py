"""Make up a small dataset, so the app runs without the real one.

Nothing here comes from Elliptic++ or from real people. The story copies the
project's main finding: the model flags one-wallet-to-one-wallet payments, and
from step 43 the illicit payments stop looking like that.
"""

import numpy as np
import pandas as pd

from tracer.app.text import number

STEPS = range(35, 50)
PER_STEP = 240
ALERTS = 100
SHUTDOWN = 43
CUTOFF, LIMIT = 0.5, 0.75
ILLICIT, LICIT, UNKNOWN = 1, 2, 3


def make_step(step: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = step * 1000 + np.arange(PER_STEP)
    # Each transaction is paid by one or two earlier ones, so money never loops.
    links = {(int(rng.integers(max(0, i - 40), i)), i)
             for i in range(1, PER_STEP) for _ in range(rng.choice([1, 2], p=[0.75, 0.25]))}
    links = pd.DataFrame(sorted(links), columns=["source", "target"])

    illicit = rng.random(PER_STEP) < 0.15
    shape = np.where(illicit & (step < SHUTDOWN), 0.95, 0.12)
    one_to_one = rng.random(PER_STEP) < shape
    sending = np.where(one_to_one, 1, rng.integers(1, 6, PER_STEP))
    receiving = np.where(one_to_one, 1, rng.integers(2, 8, PER_STEP))
    score = np.where(one_to_one, rng.beta(12, 1.5, PER_STEP), rng.beta(1.2, 9, PER_STEP))
    known = rng.random(PER_STEP) < 0.5
    txs = pd.DataFrame({
        "txId": ids, "step": step,
        "class": np.where(~known, UNKNOWN, np.where(illicit, ILLICIT, LICIT)),
        "total_BTC": rng.lognormal(-1.5, 1.8, PER_STEP), "fees": rng.lognormal(-7.5, 0.7, PER_STEP),
        "size": 44 + 148 * sending + 34 * (receiving - 1),
        "num_input_addresses": sending, "num_output_addresses": receiving,
        "in_txs_degree": links["target"].value_counts().reindex(range(PER_STEP), fill_value=0),
        "out_txs_degree": links["source"].value_counts().reindex(range(PER_STEP), fill_value=0),
        "one_to_one": one_to_one, "score": score,
    })
    txs["rank"] = txs["score"].rank(method="first", ascending=False).astype(int)
    txs["alert"] = txs["rank"] <= ALERTS
    for column in ["sender_earlier_txs", "sender_earlier_illicit", "sender_earlier_licit"]:
        txs[column] = np.where(txs["alert"], 0, np.nan)
    return txs, links + step * 1000


def make_reasons(alerts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in alerts.itertuples():
        push = np.log(t.score / (1 - t.score)) + 3  # further above the usual score, more push
        found = [
            ("anonymized", False, 0.6 * push, "Anonymized feature (made up)"),
            ("size", True, 0.3 * push, f"{t.size} bytes of transaction data"),
            ("sending wallets", True, 0.07 * push, f"{t.num_input_addresses} sending wallet(s)"),
            ("fee", True, -0.05 * abs(push), f"{number(t.fees)} BTC paid in fees"),
            ("money out", True, 0.03 * push, f"{number(t.total_BTC)} BTC sent in total"),
        ]
        found.sort(key=lambda r: -abs(r[2]))
        rows += [(t.txId, "this", topic, readable, part, topic, text)
                 for topic, readable, part, text in found]
    return pd.DataFrame(rows, columns=["txId", "role", "topic", "readable", "contribution",
                                       "feature", "text"])


def make_demo(seed: int = 0) -> dict[str, pd.DataFrame]:
    """Return the same tables tracer.cases writes, filled with made-up values."""
    rng = np.random.default_rng(seed)
    made = [make_step(step, rng) for step in STEPS]
    txs = pd.concat([t for t, _ in made], ignore_index=True)

    illicit = txs[txs["class"] == ILLICIT]
    periods = illicit.groupby("step")["score"].agg(
        known_illicit="size", caught=lambda s: int((s >= CUTOFF).sum())).reset_index()
    periods["missed"] = 1 - (periods["caught"] + 1) / (periods["known_illicit"] + 2)
    periods["limit"] = LIMIT
    periods["alarm"] = periods["missed"] > LIMIT
    periods["stale"] = periods["alarm"].cummax()
    return {"transactions": txs, "links": pd.concat([l for _, l in made], ignore_index=True),
            "reasons": make_reasons(txs[txs["alert"]]), "periods": periods}
