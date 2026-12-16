# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""Tests for the volatility target timing and lookahead safety."""
import numpy as np
import pandas as pd
import pytest

from backend.app.ml.vol_models import ANN, H, vol_wide


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    lr = rng.normal(0, 0.01, 150)
    idx = pd.bdate_range("2020-01-01", periods=150)
    return pd.DataFrame({"A": 100 * np.exp(np.cumsum(lr))}, index=idx)


def test_target_covers_days_t_plus_2_to_t_plus_22(toy):
    _, target = vol_wide(toy)
    t = 70
    r = np.log(toy["A"]).diff().values
    expected = np.sqrt(ANN * np.mean(r[t + 2:t + 2 + H] ** 2))
    assert target["A"].iloc[t] == pytest.approx(expected)


def test_vol_features_ignore_the_future(toy):
    full, _ = vol_wide(toy)
    cut = 100
    part, _ = vol_wide(toy.iloc[:cut + 1])
    for name in full:
        pd.testing.assert_frame_equal(full[name].iloc[:cut + 1], part[name],
                                      check_exact=False, rtol=1e-9, atol=1e-12)
