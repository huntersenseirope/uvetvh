# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""Tests for the risk-sizing helpers."""
import numpy as np
import pandas as pd
import pytest

from backend.app.backtest.run_vol_sizing import exposure_from_ewma, inv_vol_weights


def test_inv_vol_weights_sum_to_one_and_favor_low_vol():
    idx = pd.bdate_range("2020-01-01", periods=3)
    px = pd.DataFrame(100.0, index=idx, columns=["A", "B"])
    sigma = pd.DataFrame({"A": [0.1] * 3, "B": [0.3] * 3}, index=idx)
    w = inv_vol_weights(px, sigma, [idx[1]])
    assert w.loc[idx[1]].sum() == pytest.approx(1.0)
    assert w.loc[idx[1], "A"] == pytest.approx(0.75)      # (1/0.1) / (1/0.1 + 1/0.3)
    assert w.loc[idx[0]].isna().all()                     # no trade on other days


def test_exposure_is_capped_and_scales_down_in_wild_markets():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(1)
    calm = pd.DataFrame({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 400)))}, index=idx)
    wild = pd.DataFrame({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.05, 400)))}, index=idx)
    assert exposure_from_ewma(calm).max() <= 1.0 + 1e-12   # never levered
    assert exposure_from_ewma(calm).iloc[-1] == pytest.approx(1.0)
    assert exposure_from_ewma(wild).iloc[-1] < 0.5         # de-risks when volatile
