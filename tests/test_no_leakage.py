import numpy as np
import pandas as pd
import pytest

from synapse import data
from synapse.evaluate import walk_forward_folds
from synapse.features import build_features, build_target


@pytest.fixture(scope="module")
def prices():
    return data.load().loc[:"2016-12-31"]


def test_features_only_use_the_past(prices):
    """Cutting off the future must not change any feature value we already had."""
    full = build_features(prices)
    cut = prices.index[1500]
    truncated = build_features(prices.loc[:cut])
    pd.testing.assert_frame_equal(full.loc[:cut], truncated, check_exact=False, rtol=1e-9)


def test_target_only_depends_on_the_next_five_days(prices):
    t = prices.index[1000]
    y = build_target(prices)
    # Change every price more than 5 days after t: the label at t must not move.
    tampered = prices.copy()
    later = tampered.index > prices.index[1005]
    tampered.loc[later, "spy"] *= np.linspace(0.5, 2.0, later.sum())
    assert build_target(tampered).loc[t] == y.loc[t]
    # Change a price inside the window: the label can move, i.e. it really looks ahead.
    tampered = prices.copy()
    tampered.loc[prices.index[1003], "spy"] *= 0.85
    assert build_target(tampered).loc[t] == 1.0


def test_target_threshold_ignores_the_future(prices):
    y = build_target(prices)
    t = prices.index[1200]
    assert build_target(prices.loc[: prices.index[1205]]).loc[t] == y.loc[t]


def test_folds_leave_a_gap_of_horizon_days():
    idx = pd.bdate_range("2010-01-01", "2014-12-31")
    for fold in walk_forward_folds(idx, 2012, horizon=5):
        gap = idx.get_loc(fold.test_start) - idx.get_loc(fold.train_end)
        assert gap == 6  # 5 dropped days between the last train day and the first test day
        assert fold.train_end < fold.test_start
