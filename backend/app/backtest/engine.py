# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""Minimal daily backtester. Research / paper trading only. Not financial advice.

TIMING: target weights in row t are decided at the CLOSE of day t, executed at the
CLOSE of t+1, and first earn the return of day t+2 (decision D-009).
Rows that are entirely NaN mean "no trade that day" (positions just drift).
CASH: if rf_annual_pct is given, uninvested weight earns the PREVIOUS day's rate (D-024);
otherwise cash earns 0% (the original behaviour).
"""
import numpy as np
import pandas as pd


def month_end_dates(index):
    """Last trading day of each month in a DatetimeIndex."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().values)


def daily_rf(index, rf_annual_pct):
    """Daily cash return per date from an annual % yield series (previous day's rate)."""
    if rf_annual_pct is None:
        return np.zeros(len(index))
    s = rf_annual_pct.sort_index().reindex(index, method="ffill").shift(1).fillna(0.0)
    return (s / 100 / 252).values


def run_backtest(px, target_weights, cost_bps=5.0, slippage_bps=5.0, rf_annual_pct=None):
    """px: adj_close, rows=dates, cols=tickers. target_weights: same shape, NaN rows = no trade."""
    rets = px.pct_change().fillna(0.0)
    rf_d = daily_rf(px.index, rf_annual_pct)
    exec_w = target_weights.reindex(px.index).shift(1)      # 1-day execution delay
    cost_rate = (cost_bps + slippage_bps) / 1e4
    w = np.zeros(px.shape[1])                               # weights held coming into the day
    rows = []
    for i, d in enumerate(px.index):
        r = rets.iloc[i].values
        gross = float(w @ r) + (1.0 - float(w.sum())) * rf_d[i]   # stocks + interest on cash
        w_drift = w * (1 + r) / (1 + gross)                 # weights after prices moved
        target = exec_w.iloc[i]
        if target.notna().any():                            # rebalance at today's close
            t = target.fillna(0.0).values
            turnover = float(np.abs(t - w_drift).sum())
            cost = turnover * cost_rate
            w = t
        else:
            turnover, cost = 0.0, 0.0
            w = w_drift
        net = (1 + gross) * (1 - cost) - 1                  # cost paid at today's close
        rows.append((d, gross, net, turnover, cost))
    res = pd.DataFrame(rows, columns=["date", "gross_ret", "net_ret", "turnover", "cost"])
    res = res.set_index("date")
    res["nav"] = (1 + res["net_ret"]).cumprod()
    return res


def metrics(res, periods=252, rf_annual_pct=None):
    """Headline numbers. Sharpe is on EXCESS returns when rf_annual_pct is given, else rf = 0%."""
    r = res["net_ret"]
    ex = r - daily_rf(res.index, rf_annual_pct)
    years = len(r) / periods
    return pd.Series({
        "CAGR": res["nav"].iloc[-1] ** (1 / years) - 1,
        "Volatility": r.std() * np.sqrt(periods),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(periods),
        "MaxDrawdown": (res["nav"] / res["nav"].cummax() - 1).min(),
        "Turnover_per_yr": res["turnover"].sum() / years,
        "CostDrag_per_yr": res["cost"].sum() / years,
        "FinalNAV": res["nav"].iloc[-1],
    })
