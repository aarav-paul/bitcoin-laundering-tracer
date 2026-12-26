import numpy as np
import pandas as pd
import pytest

from tracer.cases import (
    check_twins, describe, explain, one_to_one, periods, rank_in_step, rule_results,
    sender_history, sentence, TWINS,
)

PAST = np.arange(100.0)


def test_every_kind_of_feature_is_described():
    assert describe("fees") == ("this", "fee", True)
    assert describe("senders_fees") == ("senders", "fee", True)
    assert describe("senders_of_senders_fees") == ("senders_of_senders", "fee", True)
    assert describe("receivers_Local_feature_7") == ("receivers", "anonymized", False)
    assert describe("Aggregate_feature_7") == ("neighbours", "anonymized", False)
    with pytest.raises(ValueError):
        describe("mystery")


def test_sentence_compares_with_past_licit_transactions():
    assert "Higher than 90%" in sentence("fees", 90, PAST)
    assert "Lower than 94%" in sentence("fees", 5, PAST)
    assert "usual range" in sentence("fees", 50, PAST)
    assert sentence("senders_fees", np.nan, PAST) == "Transactions paying in: none in the data"


def test_common_value_is_not_called_unusual():
    assert "usual range" in sentence("num_input_addresses", 1, np.array([1.0] * 90 + [5.0] * 10))


def test_reasons_add_up_and_are_sorted_by_strength():
    alerts = pd.DataFrame({"txId": [7], "step": 35, "class": 1, "fees": [90.0],
                           "in_BTC_min": [1.0], "in_BTC_max": [99.0], "Local_feature_3": [0.0]})
    licit = pd.DataFrame({c: PAST for c in ["fees", "in_BTC_min", "in_BTC_max", "Local_feature_3"]})
    got = explain(alerts, np.array([[0.5, -0.2, 1.0, 2.0]]), licit)
    assert got["topic"].tolist() == ["anonymized", "money in", "fee"]
    np.testing.assert_allclose(got["contribution"], [2.0, 0.8, 0.5])
    assert got["feature"][1] == "in_BTC_max"
    assert "unknown" in got["text"][0]


def test_rank_restarts_each_step():
    steps = pd.Series([35, 35, 36, 36])
    assert rank_in_step(steps, np.array([0.1, 0.9, 0.8, 0.2])).tolist() == [2, 1, 1, 2]


def test_sender_history_counts_only_earlier_steps_and_known_labels():
    txs = pd.DataFrame({"txId": [1, 2, 3, 4, 5, 6], "step": [10, 20, 36, 37, 37, 38],
                        "class": [1, 2, 1, 1, 1, 1]})
    senders = pd.DataFrame({"input_address": ["a", "b", "a", "a", "b", "a", "a", "c"],
                            "txId": [1, 2, 2, 3, 4, 4, 6, 5]})
    got = sender_history(txs[txs["txId"].isin([4, 5])], txs, senders)
    # Transaction 3 is earlier but its label came after training, and 6 is later.
    assert got.loc[4].tolist() == [3, 1, 1]
    assert got.loc[5].tolist() == [0, 0, 0]


def test_model_stays_stale_after_the_alarm():
    live = pd.DataFrame({"missed": [0.1, 0.9, 0.2], "illicit": 5, "caught": 1}, index=[42, 43, 44])
    got = periods(pd.DataFrame({"missed": [0.3, 0.5]}), live)
    assert got["alarm"].tolist() == [False, True, False]
    assert got["stale"].tolist() == [False, True, True]


def test_disguised_feature_is_explained_with_the_readable_value():
    alerts = pd.DataFrame({"txId": [7], "step": 35, "class": 1, "fees": [90.0],
                           "Local_feature_2": [-0.3]})
    licit = pd.DataFrame({"fees": PAST, "Local_feature_2": PAST})
    got = explain(alerts, np.array([[0.1, 2.0]]), licit)
    assert got["topic"].tolist() == ["fee"]
    assert got["feature"][0] == "fees"
    assert got["text"][0].startswith("90 BTC paid in fees. Higher than 90%")


def test_wrong_twin_is_rejected():
    past = pd.DataFrame({known: PAST for known in TWINS.values()})
    good = past.assign(**{hidden: PAST * 2 - 5 for hidden in TWINS})
    check_twins(good)
    with pytest.raises(ValueError, match="Local_feature_2 "):
        check_twins(good.assign(Local_feature_2=-PAST))


def test_one_to_one_rule():
    txs = pd.DataFrame({"num_input_addresses": [1, 1, 1, 2], "num_output_addresses": [1, 1, 2, 1],
                        "class": [1, 2, 1, 2]})
    assert one_to_one(txs).tolist() == [True, True, False, False]
    got = rule_results(txs)
    assert (got["precision"], got["recall"], got["share_of_licit_flagged"]) == (0.5, 0.5, 0.5)


def test_rule_that_catches_nothing_scores_zero():
    txs = pd.DataFrame({"num_input_addresses": [1, 2], "num_output_addresses": 1, "class": [2, 1]})
    assert rule_results(txs)["f1"] == 0
