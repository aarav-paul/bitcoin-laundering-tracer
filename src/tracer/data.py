"""Load transactions and split them by time, without letting the future leak in.

Rules this module enforces:
- Every training step comes before every tuning step, and those before testing.
- Loading never computes anything across rows (no scaling, no filling in
  averages). Anything learned from data must be fitted on training rows only.
- The transaction ID, time step and class are never model features.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tracer.download import RAW_DIR

ILLICIT, LICIT, UNKNOWN = 1, 2, 3
TRAIN_END, TUNE_END = 29, 34
NOT_FEATURES = ["txId", "step", "class"]


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    tune: pd.DataFrame
    test: pd.DataFrame


def load_transactions(raw_dir: Path = RAW_DIR, include_incomplete: bool = False) -> pd.DataFrame:
    """Return one row per transaction: txId, step, class and the features.

    Transactions with missing values are left out by default. None of them are
    illicit, so a model could learn "missing means licit" (docs/data-notes.md).
    """
    features = pd.read_csv(raw_dir / "txs_features.csv", engine="pyarrow")
    classes = pd.read_csv(raw_dir / "txs_classes.csv")
    txs = features.rename(columns={"Time step": "step"}).merge(
        classes, on="txId", how="left", validate="one_to_one"
    )
    if txs["class"].isna().any():
        raise ValueError("some transactions have no entry in txs_classes.csv")
    if not include_incomplete:
        txs = txs.dropna()
    return txs.reset_index(drop=True)


def check_no_future(past: pd.DataFrame, future: pd.DataFrame) -> None:
    """Raise unless every row of `past` is from an earlier step than all of `future`."""
    if past.empty or future.empty:
        raise ValueError("a period has no transactions")
    if past["step"].max() >= future["step"].min():
        raise ValueError(
            f"future data leak: step {past['step'].max()} is in the earlier period, "
            f"but the later period starts at step {future['step'].min()}"
        )
    if past["txId"].isin(future["txId"]).any():
        raise ValueError("future data leak: a transaction is in both periods")


def split_by_time(
    txs: pd.DataFrame, train_end: int = TRAIN_END, tune_end: int = TUNE_END
) -> Split:
    """Train on steps up to train_end, tune up to tune_end, test on the rest."""
    split = Split(
        train=txs[txs["step"] <= train_end],
        tune=txs[(txs["step"] > train_end) & (txs["step"] <= tune_end)],
        test=txs[txs["step"] > tune_end],
    )
    check_no_future(split.train, split.tune)
    check_no_future(split.tune, split.test)
    return split


def labeled(txs: pd.DataFrame) -> pd.DataFrame:
    """Keep only transactions known to be illicit or licit."""
    return txs[txs["class"] != UNKNOWN]


def to_xy(txs: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return features and target, where 1 means illicit and 0 means licit."""
    if (txs["class"] == UNKNOWN).any():
        raise ValueError("unknown transactions have no target; call labeled() first")
    return txs.drop(columns=NOT_FEATURES), (txs["class"] == ILLICIT).astype(int)
