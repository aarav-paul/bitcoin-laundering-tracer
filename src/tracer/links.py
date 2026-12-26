"""Helpers for the links between transactions."""

import numpy as np
import pandas as pd


def own_features(txs: pd.DataFrame) -> pd.DataFrame:
    """Drop features computed from linked transactions."""
    return txs.drop(columns=[c for c in txs if c.startswith("Aggregate")
                             or c in ("in_txs_degree", "out_txs_degree")])


def rewire(edges: pd.DataFrame, txs: pd.DataFrame, kind: str, seed: int) -> pd.DataFrame:
    """Return the links to use.

    Shuffling reassigns who receives each link within its time step. Every
    transaction keeps its number of incoming and outgoing links, so only who is
    connected to whom changes.
    """
    if kind == "none":
        return edges.iloc[:0]
    edges = edges[edges["txId1"].isin(txs["txId"]) & edges["txId2"].isin(txs["txId"])]
    if kind == "shuffled":
        step = edges["txId1"].map(txs.set_index("txId")["step"])
        edges = edges.assign(txId2=edges.groupby(step)["txId2"].transform(
            lambda ids: np.random.default_rng([seed, len(ids)]).permutation(ids)))
    return edges
