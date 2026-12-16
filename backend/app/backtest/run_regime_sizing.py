# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""Regime exposure scaling vs volatility targeting. Pre-registered: see docs/DECISIONS.md D-022.

Run from repo root:  python -m backend.app.backtest.run_regime_sizing
Research / paper trading only. Not financial advice.
Exposure rules (fixed before results): regime = 1 - P(turbulent); vol target = 15% / EWMA vol.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.app.backtest.engine import metrics, month_end_dates, run_backtest
from backend.app.backtest.run_baselines import load
from backend.app.backtest.run_vol_sizing import exposure_from_ewma
from backend.app.ml.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "docs" / "figures"


def ew_at(px, dates):
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    w.loc[dates] = 1 / px.shape[1]
    return w


def main():
    p = pd.read_parquet(ROOT / "data" / "processed" / "preds_regime.parquet")
    p["date"] = pd.to_datetime(p["date"])
    p = p.set_index("date")
    px_full, _ = load()
    px = px_full.loc[p.index.min():p.index.max()]
    monthly, weekly = month_end_dates(px.index), px.index[::5]

    e_vt = exposure_from_ewma(px_full).reindex(px.index)
    e_rg = (1 - p["p_turb"]).reindex(px.index)
    e_mn = np.minimum(e_vt, e_rg)

    strategies = {
        "EW monthly (no scaling)": ew_at(px, monthly),
        "VolTarget monthly": ew_at(px, monthly).mul(e_vt, axis=0),
        "VolTarget weekly": ew_at(px, weekly).mul(e_vt, axis=0),
        "Regime weekly": ew_at(px, weekly).mul(e_rg, axis=0),
        "Min(regime,VT) weekly": ew_at(px, weekly).mul(e_mn, axis=0),
    }
    res = {n: run_backtest(px, w) for n, w in strategies.items()}

    print(f"Window: {px.index[0].date()} -> {px.index[-1].date()} (10 bps cost; cash earns 0%)")
    tab = pd.DataFrame({n: metrics(r) for n, r in res.items()}).T
    tab["Calmar"] = tab["CAGR"] / tab["MaxDrawdown"].abs()
    print("\n=== Results ===")
    print(tab[["CAGR", "Volatility", "Sharpe", "MaxDrawdown", "Calmar", "Turnover_per_yr"]]
          .round(3).to_string())

    print("\n=== Average exposure at weekly dates ===")
    for n, e in [("VolTarget", e_vt), ("Regime", e_rg), ("Min(regime,VT)", e_mn)]:
        s = e.loc[weekly]
        print(f"  {n:<15} mean {s.mean():.2f}  min {s.min():.2f} ({s.idxmin().date()})")

    yearly = pd.DataFrame({n: (1 + r["net_ret"]).groupby(r.index.year).prod() - 1
                           for n, r in res.items()})
    print("\n=== Calendar-year returns (%) ===")
    print((yearly * 100).round(1).to_string())

    print("\n=== Exposure through 2020 ===")
    for d in ["2020-02-21", "2020-03-13", "2020-03-31", "2020-04-30", "2020-06-30", "2020-12-31"]:
        t = pd.Timestamp(d)
        print(f"  {d}: vol-target {e_vt.asof(t):.2f} | regime {e_rg.asof(t):.2f}")

    plt.figure(figsize=(10, 5))
    for n in ["EW monthly (no scaling)", "VolTarget monthly", "Regime weekly"]:
        res[n]["nav"].plot(label=n)
    plt.yscale("log"); plt.legend(); plt.title("Regime vs vol-target exposure (net of costs)")
    plt.savefig(FIG / "09_regime_sizing.png", dpi=120, bbox_inches="tight")

    key = lambda n: n.lower().replace("(", "").replace(")", "").replace(",", "_").replace(" ", "_")
    log_run(
        experiment="regime_sizing", run_name="regime_sizing_v1",
        params={"regime_rule": "1 - p_turb", "vol_target": 0.15, "rebalance": "weekly+monthly",
                "cost_bps_total": 10, "preregistered": "D-022"},
        metrics={**{f"sharpe_{key(n)}": tab.loc[n, "Sharpe"] for n in tab.index},
                 **{f"maxdd_{key(n)}": tab.loc[n, "MaxDrawdown"] for n in tab.index},
                 **{f"ret2020_{key(n)}": yearly.loc[2020, n] for n in yearly.columns}},
        artifacts=[FIG / "09_regime_sizing.png"],
    )


if __name__ == "__main__":
    main()
