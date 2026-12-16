# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Does forecast-based risk sizing help? Inverse-vol weights and portfolio vol targeting.

Run from repo root:  python -m backend.app.backtest.run_vol_sizing
Research / paper trading only. Not financial advice.
Settings (15% target vol, EWMA 0.94, exposure cap 1.0, monthly rebalance) were fixed
BEFORE looking at results. All strategies start in cash until the first month-end.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.app.backtest.engine import metrics, month_end_dates, run_backtest
from backend.app.backtest.run_baselines import ew_monthly, load
from backend.app.ml.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "docs" / "figures"
TARGET_VOL = 0.15


def inv_vol_weights(px, sigma, dates):
    """Weights proportional to 1 / forecast vol on each rebalance date (long-only, sum to 1)."""
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in dates:
        s = sigma.loc[d].dropna()
        s = s[s > 0]
        row = pd.Series(0.0, index=px.columns)
        row[s.index] = (1 / s) / (1 / s).sum()
        w.loc[d] = row
    return w


def exposure_from_ewma(px_full, target=TARGET_VOL, cap=1.0):
    """Invested fraction = target / EWMA vol of the equal-weight portfolio, capped (no leverage)."""
    ew = px_full.pct_change().mean(axis=1).fillna(0.0)
    vol = np.sqrt(252 * (ew ** 2).ewm(alpha=0.06, adjust=False).mean())
    return (target / vol).clip(upper=cap)


def main():
    px_full, _ = load()
    p = pd.read_parquet(ROOT / "data" / "processed" / "preds_vol.parquet")
    p["date"] = pd.to_datetime(p["date"])
    px = px_full.loc[p["date"].min():p["date"].max()]
    sig = {c: p.pivot(index="date", columns="ticker", values=c).reindex(px.index)
           for c in ["rv21", "har", "gbm"]}
    months = month_end_dates(px.index)
    expo = exposure_from_ewma(px_full).reindex(px.index)

    ew = ew_monthly(px)
    iv_har = inv_vol_weights(px, sig["har"], months)
    strategies = {
        "EW monthly": ew,
        "InvVol naive": inv_vol_weights(px, sig["rv21"], months),
        "InvVol HAR": iv_har,
        "InvVol GBM": inv_vol_weights(px, sig["gbm"], months),
        "EW + vol target": ew.mul(expo, axis=0),
        "InvVol HAR + vol target": iv_har.mul(expo, axis=0),
    }
    res = {n: run_backtest(px, w) for n, w in strategies.items()}

    print(f"Window: {px.index[0].date()} -> {px.index[-1].date()}  (10 bps cost, monthly rebalance)")
    tab = pd.DataFrame({n: metrics(r) for n, r in res.items()}).T
    tab["Calmar"] = tab["CAGR"] / tab["MaxDrawdown"].abs()
    cols = ["CAGR", "Volatility", "Sharpe", "MaxDrawdown", "Calmar", "Turnover_per_yr", "CostDrag_per_yr"]
    print("\n=== Risk sizing results ===")
    print(tab[cols].round(3).to_string())

    e = expo.loc[months]
    print(f"\nVol-target exposure at rebalances: mean {e.mean():.2f}, min {e.min():.2f} "
          f"({e.idxmin().date()}), share of months fully invested {(e >= 0.999).mean():.0%}")

    yearly = pd.DataFrame({n: (1 + r["net_ret"]).groupby(r.index.year).prod() - 1
                           for n, r in res.items()})
    print("\n=== Calendar-year returns ===")
    print((yearly * 100).round(1).to_string())

    plt.figure(figsize=(10, 5))
    for n in ["EW monthly", "InvVol HAR", "EW + vol target"]:
        res[n]["nav"].plot(label=n)
    plt.yscale("log"); plt.legend(); plt.title("Risk sizing vs equal-weight (net of costs)")
    plt.savefig(FIG / "08_vol_sizing.png", dpi=120, bbox_inches="tight")
    print(f"\nSaved {FIG / '08_vol_sizing.png'}")

    key = lambda n: n.lower().replace(" + ", "_").replace(" ", "_")
    log_run(
        experiment="risk_sizing", run_name="sizing_v1",
        params={"target_vol": TARGET_VOL, "ewma_alpha": 0.06, "cap": 1.0,
                "rebalance": "monthly", "cost_bps_total": 10, "vol_forecast": "preds_vol.parquet"},
        metrics={**{f"sharpe_{key(n)}": tab.loc[n, "Sharpe"] for n in tab.index},
                 **{f"maxdd_{key(n)}": tab.loc[n, "MaxDrawdown"] for n in tab.index}},
        artifacts=[FIG / "08_vol_sizing.png"],
    )


if __name__ == "__main__":
    main()
