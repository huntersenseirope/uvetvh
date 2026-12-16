# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Backtester tests on synthetic data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from backend.app.backtest.engine import run_backtest
from backend.app.backtest.splits import walk_forward_splits


@pytest.fixture
def toy():
    idx = pd.date_range("2020-01-01", periods=4)
    px = pd.DataFrame({"A": [100.0, 110.0, 132.0, 171.6]}, index=idx)   # +10%, +20%, +30%
    w = pd.DataFrame(np.nan, index=idx, columns=["A"])
    w.iloc[0] = 1.0                                                      # decided at close of day 0
    return px, w


def test_execution_delay_no_lookahead(toy):
    px, w = toy
    res = run_backtest(px, w, cost_bps=0, slippage_bps=0)
    assert res["net_ret"].iloc[1] == pytest.approx(0.0)    # day 1: still in cash (+10% NOT earned)
    assert res["net_ret"].iloc[2] == pytest.approx(0.20)   # first return earned is day 2's
    assert res["net_ret"].iloc[3] == pytest.approx(0.30)


def test_costs_are_charged(toy):
    px, w = toy
    res = run_backtest(px, w, cost_bps=5, slippage_bps=5)  # 10 bps on turnover of 1.0
    assert res["net_ret"].iloc[1] == pytest.approx(-0.001)
    assert res["cost"].sum() == pytest.approx(0.001)


def test_splits_are_chronological_and_embargoed():
    splits = walk_forward_splits(2000, min_train=500, test_len=100, embargo=10)
    assert len(splits) > 5
    for tr, te in splits:
        assert tr[-1] + 10 < te[0]                         # gap between train and test
    for (_, te1), (_, te2) in zip(splits, splits[1:]):
        assert te1[-1] < te2[0]                            # test blocks never overlap


def test_last_partial_fold_keeps_recent_days():
    splits = walk_forward_splits(2050, min_train=500, test_len=100, embargo=10)
    assert splits[-1][1][-1] == 2049         # the very last day is covered
    assert len(splits[-1][1]) == 50


def test_cash_earns_interest(toy):
    px, w = toy
    cash_only = w.copy()
    cash_only[:] = np.nan                                   # never invest
    rf = pd.Series(2.52, index=px.index)                    # 2.52% / 252 = 0.0001 per day
    res = run_backtest(px, cash_only, cost_bps=0, slippage_bps=0, rf_annual_pct=rf)
    assert res["net_ret"].iloc[0] == pytest.approx(0.0)     # no previous-day rate on day 0
    assert res["net_ret"].iloc[1:].tolist() == pytest.approx([0.0001] * 3)
