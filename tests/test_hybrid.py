import numpy as np
import pandas as pd

from tracer.hybrid import neighbour_features, step_blocks

# Money flows 10 -> 12, 11 -> 12, 12 -> 13. Transaction 14 has no links.
TXS = pd.DataFrame({"txId": [10, 11, 12, 13, 14], "step": 1})
OWN = pd.DataFrame({"fees": [1.0, 3.0, 5.0, 7.0, 100.0]})
EDGES = pd.DataFrame({"txId1": [10, 11, 12], "txId2": [12, 12, 13]})


def test_neighbour_averages():
    got = neighbour_features(TXS, OWN, EDGES)
    nan = np.nan
    np.testing.assert_array_equal(got["senders_fees"], [nan, nan, 2, 5, nan])
    np.testing.assert_array_equal(got["receivers_fees"], [5, 5, 7, nan, nan])
    np.testing.assert_array_equal(got["senders_of_senders_fees"], [nan, nan, nan, 2, nan])


def test_neighbour_averages_ignore_links_to_left_out_transactions():
    got = neighbour_features(TXS, OWN, pd.DataFrame({"txId1": [999], "txId2": [12]}))
    assert got.isna().all().all()


def test_blocks_cover_each_step_once_in_order():
    blocks = step_blocks(np.repeat(np.arange(1, 35), 3))
    assert len(blocks) == 4
    assert np.concatenate(blocks).tolist() == list(range(1, 35))
