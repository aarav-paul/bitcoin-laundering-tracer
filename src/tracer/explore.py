"""Print the dataset facts recorded in docs/data-notes.md.

    uv run python -m tracer.explore
"""

import pandas as pd

from tracer.data import ILLICIT, LICIT, UNKNOWN
from tracer.download import RAW_DIR

PERIODS = {"train": (1, 29), "tune": (30, 34), "test": (35, 49)}
TOP_K = 100


def labels_per_step(txs: pd.DataFrame) -> pd.DataFrame:
    """Count labels per step, with the best precision@100 a perfect model could get."""
    counts = pd.crosstab(txs["step"], txs["class"]).reindex(
        columns=[ILLICIT, LICIT, UNKNOWN], fill_value=0
    )
    counts.columns = ["illicit", "licit", "unknown"]
    counts["max_p_at_100"] = counts["illicit"].clip(upper=TOP_K) / TOP_K
    return counts


def main() -> None:
    features = pd.read_csv(RAW_DIR / "txs_features.csv", engine="pyarrow")
    classes = pd.read_csv(RAW_DIR / "txs_classes.csv")
    edges = pd.read_csv(RAW_DIR / "txs_edgelist.csv")
    senders = pd.read_csv(RAW_DIR / "AddrTx_edgelist.csv")

    txs = features[["txId", "Time step"]].rename(columns={"Time step": "step"})
    txs["missing"] = features.isna().any(axis=1)
    txs = txs.merge(classes, on="txId", validate="one_to_one")

    counts = labels_per_step(txs)
    print("Labels per step\n", counts.to_string())
    for name, (first, last) in PERIODS.items():
        print(name, counts.loc[first:last, ["illicit", "licit", "unknown"]].sum().to_dict())
    first, last = PERIODS["test"]
    print(f"mean best-possible precision@100 in test: "
          f"{counts.loc[first:last, 'max_p_at_100'].mean():.3f}")

    print("\nRows with missing values, by class:",
          txs.groupby("class")["missing"].sum().to_dict())

    step = txs.set_index("txId")["step"]
    print("Edges crossing time steps:",
          int((edges["txId1"].map(step) != edges["txId2"].map(step)).sum()))

    original = features.filter(regex="^(Local|Aggregate)")
    early = original[features["Time step"] <= PERIODS["tune"][1]]
    print(f"Largest |mean| of an original feature: all steps {original.mean().abs().max():.1e}, "
          f"steps 1-34 {early.mean().abs().max():.2f}")

    senders = senders.merge(txs, on="txId")
    known = set(senders.loc[senders["step"] < first, "input_address"])
    test = senders[senders["step"] >= first]
    seen = test["input_address"].isin(known).groupby([test["class"], test["txId"]]).any()
    print("Test transactions with a sender wallet seen before step 35:",
          seen.groupby("class").agg(["sum", "count"]).to_dict("index"))

    busiest = senders[senders["class"] == ILLICIT].groupby("input_address")["txId"].nunique()
    print("Most illicit transactions sent by single wallets:", busiest.nlargest(3).tolist())


if __name__ == "__main__":
    main()
