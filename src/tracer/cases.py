"""Prepare everything the investigator app shows.

    uv run python -m tracer.cases      # run tracer.hybrid first

Trains the alert model (XGBoost with neighbour averages) on steps 1-34, scores
steps 35-49, and writes four tables to data/app/:

- transactions: every scored transaction, its rank in its step and readable facts
- links:        money flowing from one transaction to another
- reasons:      what pushed each alert's score up or down
- periods:      whether the drift alarm says the model can still be trusted

An alert is one of the 100 highest-scoring transactions in its step. Wallet
addresses are used to count a sender's earlier activity but are never written out.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from tracer import drift
from tracer.baselines import build
from tracer.data import (
    ILLICIT, LICIT, NOT_FEATURES, TUNE_END, labeled, load_transactions, split_by_time, to_xy,
)
from tracer.download import RAW_DIR
from tracer.evaluation import ROOT, SHUTDOWN
from tracer.hybrid import SCORES, neighbour_features
from tracer.links import own_features

ALERTS = 100
SEED = 0
MODEL = "all + neighbours"
OUT = ROOT / "data" / "app"

# Every readable feature: the topic it belongs to, and how to describe its value.
READABLE = {
    "total_BTC": ("money out", "{} BTC sent in total"),
    "out_BTC_total": ("money out", "{} BTC sent in total"),
    "out_BTC_min": ("money out", "{} BTC in the smallest payment out"),
    "out_BTC_max": ("money out", "{} BTC in the largest payment out"),
    "out_BTC_mean": ("money out", "{} BTC in the average payment out"),
    "out_BTC_median": ("money out", "{} BTC in the median payment out"),
    "in_BTC_total": ("money in", "{} BTC received in total"),
    "in_BTC_min": ("money in", "{} BTC in the smallest input"),
    "in_BTC_max": ("money in", "{} BTC in the largest input"),
    "in_BTC_mean": ("money in", "{} BTC in the average input"),
    "in_BTC_median": ("money in", "{} BTC in the median input"),
    "fees": ("fee", "{} BTC paid in fees"),
    "size": ("size", "{} bytes of transaction data"),
    "num_input_addresses": ("sending wallets", "{} sending wallet(s)"),
    "num_output_addresses": ("receiving wallets", "{} receiving wallet(s)"),
    "in_txs_degree": ("connections", "{} linked transaction(s) paying in"),
    "out_txs_degree": ("connections", "{} linked transaction(s) paid"),
}
# "Anonymized" features that order transactions the same way as a readable one, so
# they carry the same information. check_twins() confirms this on steps 1-34.
TWINS = {
    "Local_feature_1": "total_BTC", "Local_feature_2": "fees",
    "Local_feature_4": "num_input_addresses", "Local_feature_5": "num_output_addresses",
    "Local_feature_8": "in_BTC_min", "Local_feature_9": "in_BTC_max",
    "Local_feature_11": "in_BTC_mean", "Local_feature_16": "out_BTC_min",
    "Local_feature_17": "out_BTC_max", "Local_feature_19": "out_BTC_mean",
}
# Longest prefix first, because "senders_" also starts "senders_of_senders_".
ROLES = {
    "senders_of_senders_": "Two steps back, average",
    "senders_": "Transactions paying in, average",
    "receivers_": "Transactions paid, average",
}
FACTS = ["total_BTC", "fees", "size", "num_input_addresses", "num_output_addresses",
         "in_txs_degree", "out_txs_degree"]


def readable_name(column: str) -> str:
    """Replace a disguised feature's name with the readable one it matches."""
    prefix = next((p for p in ROLES if column.startswith(p)), "")
    name = column[len(prefix):]
    return prefix + TWINS.get(name, name)


def check_twins(past: pd.DataFrame) -> None:
    for hidden, known in TWINS.items():
        match = past[hidden].corr(past[known], method="spearman")
        if match < 0.999:
            raise ValueError(f"{hidden} does not match {known} (rank correlation {match:.4f})")


def one_to_one(txs: pd.DataFrame) -> pd.Series:
    """Mark transactions that send everything from one wallet to one wallet."""
    return (txs["num_input_addresses"] == 1) & (txs["num_output_addresses"] == 1)


def rule_results(txs: pd.DataFrame) -> dict:
    """Test a one-line rule against the model: flag every one-to-one transaction."""
    known = labeled(txs)
    flagged, illicit = one_to_one(known), known["class"] == ILLICIT
    precision, recall = illicit[flagged].mean(), flagged[illicit].mean()
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(2 * (flagged & illicit).sum() / (flagged.sum() + illicit.sum())),
            "share_of_licit_flagged": float(flagged[~illicit].mean())}


def describe(column: str) -> tuple[str, str, bool]:
    """Return whose feature this is, its topic, and whether people can read it."""
    column = readable_name(column)
    prefix = next((p for p in ROLES if column.startswith(p)), "")
    name = column[len(prefix):]
    role = prefix.rstrip("_") or "this"
    if name in READABLE:
        return role, READABLE[name][0], True
    if name.startswith("Aggregate"):
        return "neighbours", "anonymized", False
    if name.startswith("Local"):
        return role, "anonymized", False
    raise ValueError(f"no description for feature {column}")


def sentence(column: str, value: float, licit: np.ndarray) -> str:
    """State a readable feature's value and how it compares with past licit transactions."""
    prefix = next((p for p in ROLES if column.startswith(p)), "")
    if np.isnan(value):
        return f"{ROLES[prefix].removesuffix(', average')}: none in the data"
    text = READABLE[column[len(prefix):]][1].format(f"{value:,.4g}" if value < 1000 else f"{value:,.0f}")
    if prefix:
        text = f"{ROLES[prefix]}: {text}"
    licit = licit[~np.isnan(licit)]
    below, above = (licit < value).mean(), (licit > value).mean()
    if below >= 0.75:
        return f"{text}. Higher than {int(below * 100)}% of past licit transactions"
    if above >= 0.75:
        return f"{text}. Lower than {int(above * 100)}% of past licit transactions"
    return f"{text}. Within the usual range for past licit transactions"


def explain(alerts: pd.DataFrame, contributions: np.ndarray, licit: pd.DataFrame) -> pd.DataFrame:
    """Add up feature contributions by topic, with one sentence for each topic.

    The sentence uses the feature that mattered most within the topic. Anonymized
    topics get no sentence about meaning, because nobody outside knows it.
    """
    columns = [c for c in alerts if c not in NOT_FEATURES]
    topics = pd.DataFrame([describe(c) for c in columns], columns=["role", "topic", "readable"])
    values = alerts[columns].to_numpy(dtype=float)
    past = {c: licit[c].to_numpy(dtype=float)
            for c in {readable_name(c) for c, r in zip(columns, topics["readable"]) if r}}
    rows = []
    for (role, topic, readable), where in topics.groupby(list(topics)).indices.items():
        part = contributions[:, where]
        strongest = where[np.abs(part).argmax(axis=1)]
        for i, tx in enumerate(alerts["txId"]):
            column = readable_name(columns[strongest[i]])
            rows.append((tx, role, topic, readable, part[i].sum(), column,
                         sentence(column, values[i, columns.index(column)], past[column]) if readable
                         else "Anonymized by the dataset's authors, so its meaning is unknown"))
    reasons = pd.DataFrame(rows, columns=["txId", "role", "topic", "readable",
                                          "contribution", "feature", "text"])
    order = reasons["contribution"].abs().rename("strength")
    return (reasons.assign(strength=order).sort_values(["txId", "strength"], ascending=[True, False])
            .drop(columns="strength").reset_index(drop=True))


def rank_in_step(steps: pd.Series, scores: np.ndarray) -> pd.Series:
    """Number each step's transactions from the highest score down."""
    return pd.Series(scores, index=steps.index).groupby(steps).rank(
        method="first", ascending=False).astype(int)


def sender_history(alerts: pd.DataFrame, txs: pd.DataFrame, senders: pd.DataFrame) -> pd.DataFrame:
    """Count what each alert's sending wallets did in earlier steps.

    Labels are only counted up to the last training step, as later ones would not
    have been known when the model was built.
    """
    used = senders.drop_duplicates().merge(txs[["txId", "step", "class"]], on="txId")
    mine = used[used["txId"].isin(alerts["txId"])][["txId", "step", "input_address"]]
    pairs = mine.merge(used, on="input_address", suffixes=("", "_before"))
    pairs = pairs[pairs["step_before"] < pairs["step"]].drop_duplicates(["txId", "txId_before"])
    known = pairs["step_before"] <= TUNE_END
    found = pd.DataFrame({
        "txId": pairs["txId"], "sender_earlier_txs": 1,
        "sender_earlier_illicit": (pairs["class"].eq(ILLICIT) & known).astype(int),
        "sender_earlier_licit": (pairs["class"].eq(LICIT) & known).astype(int),
    }).groupby("txId").sum()
    return found.reindex(alerts["txId"], fill_value=0)


def periods(rehearsal: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """Return the alarm for each step. Once it fires, the model stays marked stale."""
    limit = rehearsal["missed"].max()
    fired = live["missed"] > limit
    return pd.DataFrame({
        "step": live.index.astype(int), "known_illicit": live["illicit"].astype(int),
        "caught": live["caught"].astype(int), "missed": live["missed"], "limit": limit,
        "alarm": fired, "stale": fired.cummax(),
    }).reset_index(drop=True)


def load_features() -> pd.DataFrame:
    txs = load_transactions()
    txs = txs.astype(dict.fromkeys(txs.select_dtypes("float64").columns, "float32"))
    own = own_features(txs).drop(columns=NOT_FEATURES)
    edges = pd.read_csv(RAW_DIR / "txs_edgelist.csv")
    return pd.concat([txs, neighbour_features(txs, own, edges)], axis=1)


def start_worker() -> None:
    global TXS
    TXS = load_features()


def watch(job: tuple) -> pd.DataFrame:
    (trained_to, until), settings = job
    return drift.watch(TXS, trained_to, until, settings, SEED)


def main() -> None:
    import xgboost

    settings = json.loads((ROOT / "results" / "hybrid.json").read_text())["versions"][MODEL]["settings"]
    with ProcessPoolExecutor(3, initializer=start_worker) as pool:
        watched = pool.map(watch, [(p, settings) for p in [*drift.REHEARSALS, drift.LIVE]])
        *rehearsals, live = watched
    status = periods(pd.concat(rehearsals), live)

    txs = load_features()
    split = split_by_time(txs)
    past, test = pd.concat([split.train, split.tune]), split.test.reset_index(drop=True)
    check_twins(past)
    model = build("xgboost", settings, SEED, 8).fit(*to_xy(labeled(past)))
    x = test.drop(columns=NOT_FEATURES)
    scores = model.predict_proba(x)[:, 1]
    saved = np.load(SCORES / "hybrid.npz")[MODEL][SEED]
    if not np.allclose(scores, saved, atol=1e-6):
        raise ValueError("the alert model does not match the one tested in tracer.hybrid")

    table = test[["txId", "step", "class", *FACTS]].assign(score=scores, one_to_one=one_to_one(test))
    table["rank"] = rank_in_step(test["step"], scores)
    table["alert"] = table["rank"] <= ALERTS
    alerts = test[table["alert"]].reset_index(drop=True)
    history = sender_history(alerts, txs, pd.read_csv(RAW_DIR / "AddrTx_edgelist.csv"))
    table = table.merge(history, left_on="txId", right_index=True, how="left", validate="one_to_one")

    # XGBoost's exact split of each score (in log-odds) into one part per feature.
    parts = model.get_booster().predict(
        xgboost.DMatrix(alerts.drop(columns=NOT_FEATURES)), pred_contribs=True)
    margin = np.log(scores[table["alert"]] / (1 - scores[table["alert"]]))
    if not np.allclose(parts.sum(axis=1), margin, atol=0.01):
        raise ValueError("the reasons do not add up to the scores")
    reasons = explain(alerts, parts[:, :-1], past[past["class"] == LICIT])

    edges = pd.read_csv(RAW_DIR / "txs_edgelist.csv").rename(
        columns={"txId1": "source", "txId2": "target"})
    all_steps = load_transactions(include_incomplete=True).set_index("txId")["step"]
    in_test = edges[edges["source"].map(all_steps) > TUNE_END]
    links = in_test[in_test["source"].isin(test["txId"]) & in_test["target"].isin(test["txId"])]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in {"transactions": table, "links": links, "reasons": reasons,
                        "periods": status}.items():
        frame.to_parquet(OUT / f"{name}.parquet", index=False)

    readable = np.array([describe(c)[2] for c in x])
    size = np.abs(parts[:, :-1])
    share = size[:, readable].sum(axis=1) / size.sum(axis=1)
    raising = reasons[reasons["readable"] & (reasons["contribution"] > 0)]
    linked = pd.concat([links["source"], links["target"]])
    known = labeled(table)
    summary = {
        "transactions": len(table), "links": len(links), "links_left_out": len(in_test) - len(links),
        "alerts": len(alerts),
        "alerts_by_class": {str(k): int(v) for k, v in alerts["class"].value_counts().items()},
        "readable_share": {"mean": float(share.mean()), "p10": float(np.quantile(share, 0.1)),
                           "p90": float(np.quantile(share, 0.9))},
        "strongest_reason_is_readable": float(reasons.drop_duplicates("txId")["readable"].mean()),
        "alerts_with_a_readable_reason_raising_the_score": raising["txId"].nunique(),
        "alerts_with_a_link": int(alerts["txId"].isin(linked).sum()),
        "alerts_with_sender_history": int((history["sender_earlier_txs"] > 0).sum()),
        "one_to_one_share_of_alerts": float(alerts.pipe(one_to_one).mean()),
        "one_to_one_rule": {
            "steps 1-34": rule_results(past),
            "steps 35-42": rule_results(known[known["step"] < SHUTDOWN]),
            "steps 43-49": rule_results(known[known["step"] >= SHUTDOWN]),
            "steps 35-49": rule_results(known),
        },
        "illicit_not_in_queue": int(((table["class"] == ILLICIT) & ~table["alert"]).sum()),
        "alarm_steps": status.loc[status["alarm"], "step"].tolist(),
        "limit": float(status["limit"].iloc[0]),
    }
    (ROOT / "results" / "cases.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    print(status.round(3).to_string())


if __name__ == "__main__":
    main()
