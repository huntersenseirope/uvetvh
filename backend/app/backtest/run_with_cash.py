"""Re-run the main sizing strategies with cash earning T-bill interest (D-024).

Run from repo root:  python -m backend.app.backtest.run_with_cash
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.backtest.engine import metrics, month_end_dates, run_backtest
from backend.app.backtest.run_baselines import load
from backend.app.backtest.run_regime_sizing import ew_at
from backend.app.backtest.run_vol_sizing import exposure_from_ewma
from backend.app.ml.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]


def main():
    rf = pd.read_parquet(ROOT / "data" / "raw" / "rf_dtb3.parquet")
    rf["date"] = pd.to_datetime(rf["date"])
    rf = rf.set_index("date")["dtb3"]

    p = pd.read_parquet(ROOT / "data" / "processed" / "preds_regime.parquet")
    p["date"] = pd.to_datetime(p["date"])
    p = p.set_index("date")
    px_full, _ = load()
    px = px_full.loc[p.index.min():p.index.max()]
    monthly, weekly = month_end_dates(px.index), px.index[::5]
    e_vt = exposure_from_ewma(px_full).reindex(px.index)
    e_rg = (1 - p["p_turb"]).reindex(px.index)

    strategies = {
        "EW monthly": ew_at(px, monthly),
        "VolTarget monthly": ew_at(px, monthly).mul(e_vt, axis=0),
        "VolTarget weekly": ew_at(px, weekly).mul(e_vt, axis=0),
        "Regime weekly": ew_at(px, weekly).mul(e_rg, axis=0),
    }
    rows = {}
    for n, w in strategies.items():
        m0 = metrics(run_backtest(px, w))
        r1 = run_backtest(px, w, rf_annual_pct=rf)
        m1 = metrics(r1, rf_annual_pct=rf)
        rows[n] = {"CAGR_cash0": m0["CAGR"], "CAGR_tbill": m1["CAGR"],
                   "Sharpe_rf0": m0["Sharpe"], "ExcessSharpe": m1["Sharpe"],
                   "MaxDD": m1["MaxDrawdown"], "Calmar": m1["CAGR"] / abs(m1["MaxDrawdown"])}
    tab = pd.DataFrame(rows).T
    print(f"Window: {px.index[0].date()} -> {px.index[-1].date()}  (10 bps cost)")
    print("\n=== With cash earning the T-bill rate ===")
    print(tab.round(3).to_string())

    never = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    bill = metrics(run_backtest(px, never, rf_annual_pct=rf))
    print(f"\nPure T-bill (always cash) CAGR over this window: {bill['CAGR']:.3%}")

    log_run(
        experiment="cash_fix", run_name="cash_rerun_v1",
        params={"rf_series": "Yahoo ^IRX (13-week T-bill yield)", "timing": "previous day's rate",
                "preregistered": "D-024"},
        metrics={**{f"excess_sharpe_{n.lower().replace(' ', '_')}": tab.loc[n, "ExcessSharpe"]
                    for n in tab.index},
                 "tbill_cagr": bill["CAGR"]},
    )


if __name__ == "__main__":
    main()
