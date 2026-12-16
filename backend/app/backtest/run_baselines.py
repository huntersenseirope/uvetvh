# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Run baseline strategies through the backtester.

Run from repo root:  python -m backend.app.backtest.run_baselines
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.app.backtest.engine import metrics, month_end_dates, run_backtest
from backend.app.backtest.splits import walk_forward_splits

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "docs" / "figures"
START = "2017-01-03"   # same start as the feature table, so all strategies compare fairly


def load():
    raw = pd.read_parquet(ROOT / "data" / "raw" / "prices_daily.parquet")
    raw["date"] = pd.to_datetime(raw["date"])
    px = raw.pivot(index="date", columns="ticker", values="adj_close").sort_index().loc[START:]
    feats = pd.read_parquet(ROOT / "data" / "processed" / "features_daily.parquet")
    mom = feats.pivot(index="date", columns="ticker", values="mom_12_1").reindex(px.index)
    return px, mom


def ew_buy_and_hold(px):
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    w.iloc[0] = 1 / px.shape[1]                       # buy once on day 1, never rebalance
    return w


def ew_monthly(px):
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    w.loc[month_end_dates(px.index)] = 1 / px.shape[1]
    return w


def momentum_top10(px, mom):
    """Each month-end hold the 10 stocks with the best 12-1 month momentum, equal weight."""
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in month_end_dates(px.index):
        s = mom.loc[d].dropna()
        if len(s) < 10:
            continue
        row = pd.Series(0.0, index=px.columns)
        row[s.nlargest(10).index] = 0.1
        w.loc[d] = row
    return w


def main():
    px, mom = load()
    print(f"Backtest: {px.index[0].date()} -> {px.index[-1].date()}, {px.shape[1]} stocks")

    strategies = {
        "EW buy-and-hold": ew_buy_and_hold(px),
        "EW monthly rebalance": ew_monthly(px),
        "Momentum top-10 monthly": momentum_top10(px, mom),
    }
    results = {name: run_backtest(px, w) for name, w in strategies.items()}

    print("\n=== Baselines (10 bps total cost per unit traded) ===")
    table = pd.DataFrame({n: metrics(r) for n, r in results.items()}).T
    print(table.round(3).to_string())

    print("\n=== Cost sensitivity: Sharpe of Momentum top-10 ===")
    for bps in [0, 5, 10, 25, 50]:
        r = run_backtest(px, strategies["Momentum top-10 monthly"], cost_bps=bps, slippage_bps=0)
        print(f"  {bps:>3} bps  Sharpe {metrics(r)['Sharpe']:.3f}   CAGR {metrics(r)['CAGR']:.3%}")

    splits = walk_forward_splits(len(px))
    print(f"\n=== Walk-forward splits (for ML models later): {len(splits)} folds ===")
    for i, (tr, te) in enumerate(splits, 1):
        print(f"  fold {i:>2}: train {px.index[tr[0]].date()} -> {px.index[tr[-1]].date()} | "
              f"test {px.index[te[0]].date()} -> {px.index[te[-1]].date()}")

    FIG.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    for n, r in results.items():
        r["nav"].plot(label=n)
    plt.yscale("log"); plt.legend(); plt.title("Baselines: net NAV after costs (log scale)")
    plt.savefig(FIG / "06_baselines_nav.png", dpi=120, bbox_inches="tight")
    print(f"\nSaved {FIG / '06_baselines_nav.png'}")


if __name__ == "__main__":
    main()
