# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Null test: does ML stock selection beat random top-10 picks? (gross of costs)
Run from repo root:  python -m backend.app.ml.null_baseline   (1-3 minutes)
Research / paper trading only. Not financial advice."""
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.backtest.engine import metrics, run_backtest
from backend.app.backtest.run_baselines import ew_monthly, load
from backend.app.ml.lgbm_forecaster import weights_from_preds

ROOT = Path(__file__).resolve().parents[3]


def main(n_sims=300, k=10, seed=0):
    preds = pd.read_parquet(ROOT / "data" / "processed" / "preds_gbm.parquet")
    preds["date"] = pd.to_datetime(preds["date"])
    px, _ = load()
    px = px.loc[preds["date"].min():]
    weekly = px.index[::5]
    pos = px.index.get_indexer(weekly)
    n = px.shape[1]

    sharpe = lambda w: metrics(run_backtest(px, w, cost_bps=0, slippage_bps=0))["Sharpe"]
    ml = sharpe(weights_from_preds(preds, px, weekly, k=k))
    ew = sharpe(ew_monthly(px))

    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_sims):
        arr = np.full((len(px), n), np.nan)
        for p in pos:
            row = np.zeros(n)
            row[rng.choice(n, k, replace=False)] = 1 / k
            arr[p] = row
        null.append(sharpe(pd.DataFrame(arr, index=px.index, columns=px.columns)))
    null = np.array(null)

    print(f"ML top-{k} weekly, gross Sharpe : {ml:.3f}")
    print(f"EW monthly, gross Sharpe        : {ew:.3f}")
    print(f"Random top-{k} weekly ({n_sims} sims): mean {null.mean():.3f}, std {null.std():.3f}, "
          f"5th-95th pct {np.percentile(null, 5):.3f} to {np.percentile(null, 95):.3f}")
    print(f"Share of random portfolios at or above ML: {(null >= ml).mean():.1%}")


if __name__ == "__main__":
    main()
