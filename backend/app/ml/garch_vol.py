# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""GARCH(1,1) volatility baseline on the same folds, rows and target as vol_models.py.

Run from repo root:  python -m backend.app.ml.garch_vol   (about a minute)
Research / paper trading only. Not financial advice.

Per stock and fold: fit zero-mean GARCH(1,1) on TRAIN returns only (same embargo as
vol_models), then run the variance recursion through the test block with FIXED parameters.
The forecast at day t uses data up to the close of t and averages the expected variance
over days t+2..t+22, matching the target definition.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

from backend.app.backtest.splits import walk_forward_splits
from backend.app.ml.tracking import log_run
from backend.app.ml.vol_models import ANN, EMBARGO, H, START, load_px, qlike

ROOT = Path(__file__).resolve().parents[3]


def garch_next_var(e, omega, alpha, beta, s2_0):
    """n[t] = variance forecast for day t+1, made with data through day t (percent^2)."""
    n = np.empty(len(e))
    s2 = s2_0
    for t in range(len(e)):
        s2 = omega + alpha * e[t] ** 2 + beta * s2
        n[t] = s2
    return n


def horizon_vol(next_var, omega, alpha, beta, h=H):
    """Annualised vol forecast for the average over days t+2..t+h+1, from the t+1 variance."""
    phi = min(alpha + beta, 0.9999)
    v = omega / (1 - phi)                                   # long-run variance
    decay = np.mean([phi ** j for j in range(1, h + 1)])    # exponents 1..21 for days t+2..t+22
    avg_var = v + (next_var - v) * decay
    return np.sqrt(ANN * np.maximum(avg_var, 1e-12) / 1e4)


def fit_params(train):
    """Returns (omega, alpha, beta, fitted_ok). Falls back to a fixed RiskMetrics-like model."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(train, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
        om, al, be = float(res.params["omega"]), float(res.params["alpha[1]"]), float(res.params["beta[1]"])
        if not (om > 0 and al >= 0 and be >= 0 and al + be < 1.0):
            raise ValueError("degenerate fit")
        return om, al, be, True
    except Exception:
        var = float(np.var(train))
        return var * 0.02, 0.06, 0.92, False                # persistence 0.98, long-run = train variance


def main():
    px = load_px()
    lr = (np.log(px).diff() * 100).loc[START:]              # returns in percent
    dates = lr.index
    preds = pd.read_parquet(ROOT / "data" / "processed" / "preds_vol.parquet")
    preds["date"] = pd.to_datetime(preds["date"])

    rows, fits = [], []
    for k, (tr, te) in enumerate(walk_forward_splits(len(dates), embargo=EMBARGO), 1):
        for tk in lr.columns:
            e_all = lr[tk].values[:te.stop]
            train = e_all[tr.start:tr.stop]
            om, al, be, ok = fit_params(train)
            fits.append((k, tk, om, al, be, ok))
            nxt = garch_next_var(e_all, om, al, be, float(np.var(train)))
            vol = horizon_vol(nxt[te.start:te.stop], om, al, be)
            rows.append(pd.DataFrame({"date": dates[te.start:te.stop], "ticker": tk, "garch": vol}))
        print(f"  fold {k:>2} done")

    g = pd.concat(rows, ignore_index=True)
    p = preds.merge(g, on=["date", "ticker"], how="inner")
    assert len(p) == len(preds), f"row mismatch: {len(p)} vs {len(preds)}"

    f = pd.DataFrame(fits, columns=["fold", "ticker", "omega", "alpha", "beta", "ok"])
    print(f"\nGARCH fits: {len(f)} total, {(~f['ok']).sum()} fell back to fixed parameters")
    print(f"Median alpha {f['alpha'].median():.3f}, beta {f['beta'].median():.3f}, "
          f"persistence {(f['alpha'] + f['beta']).median():.3f}")

    p["year"] = p["date"].dt.year
    models = ["rv21", "ewma", "har", "gbm", "garch"]
    names = {"rv21": "naive (21d)", "ewma": "EWMA", "har": "HAR", "gbm": "GBM", "garch": "GARCH(1,1)"}
    tab = pd.DataFrame({names[c]: {"QLIKE": qlike(p, c).mean(),
                                   "Mean_forecast_over_target": (p[c] / p["target"]).mean()}
                        for c in models}).T
    tab["QLIKE_vs_naive"] = 1 - tab["QLIKE"] / tab.loc["naive (21d)", "QLIKE"]
    print(f"\n=== Same {len(p):,} out-of-sample rows ({p['date'].min().date()} -> {p['date'].max().date()}) ===")
    print(tab.round(4).to_string())

    print("\n=== QLIKE by year (lower is better) ===")
    print(pd.DataFrame({names[c]: qlike(p, c).groupby(p["year"]).mean() for c in models}).round(4).to_string())

    f1 = p[p["fold"] == 1]
    print("\nFold 1 (2020) mean target vs mean forecast:")
    print(f1[["target", "rv21", "ewma", "har", "gbm", "garch"]].mean().round(3).to_string())

    log_run(
        experiment="vol_forecaster", run_name="garch_v1_h21",
        params={"model": "GARCH(1,1) zero-mean normal QMLE", "horizon": H, "embargo": EMBARGO,
                "preregistered": "D-026", "fallbacks": int((~f["ok"]).sum())},
        metrics={**{f"qlike_{c}": tab.loc[names[c], "QLIKE"] for c in models},
                 "qlike_garch_2020": float(qlike(p, "garch")[p["year"] == 2020].mean()),
                 "qlike_har_2020": float(qlike(p, "har")[p["year"] == 2020].mean())},
    )


if __name__ == "__main__":
    main()
