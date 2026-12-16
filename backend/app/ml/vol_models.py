# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Volatility forecasting: naive vs EWMA vs HAR vs gradient boosting (21-day horizon).

Run from repo root:  python -m backend.app.ml.vol_models
Research / paper trading only. Not financial advice.

TIMING (D-009): row t holds info up to the close of t. The target is realised vol over
days t+2 .. t+22 (21 days), so decisions at t, executed at t+1, are scored on what follows.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from backend.app.backtest.splits import walk_forward_splits
from backend.app.ml.lgbm_forecaster import make_model
from backend.app.ml.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]
START = "2017-01-03"
H = 21          # forecast horizon (trading days)
EMBARGO = 25    # must exceed H + 1 day execution delay
ANN = 252
HAR = ["lrv5", "lrv21", "lrv63"]
FEATS = ["lrv5", "lrv21", "lrv63", "lmkt21", "abs_ret1", "ret_21d"]


def load_px():
    raw = pd.read_parquet(ROOT / "data" / "raw" / "prices_daily.parquet")
    raw["date"] = pd.to_datetime(raw["date"])
    return raw.pivot(index="date", columns="ticker", values="adj_close").sort_index()


def vol_wide(px):
    """Wide tables (rows=dates, cols=tickers). Every feature at t uses data up to t only."""
    lr = np.log(px).diff()
    r2 = lr ** 2
    rv = lambda n: np.sqrt(ANN * r2.rolling(n).mean())
    mkt = lr.mean(axis=1)                                    # equal-weight market return
    lmkt = np.log(np.sqrt(ANN * (mkt ** 2).rolling(21).mean()).clip(lower=1e-4))
    feats = {
        "rv21": rv(21),                                      # naive forecast
        "ewma": np.sqrt(ANN * r2.ewm(alpha=0.06, adjust=False).mean()),   # lambda = 0.94
        "lrv5": np.log(rv(5).clip(lower=1e-4)),
        "lrv21": np.log(rv(21).clip(lower=1e-4)),
        "lrv63": np.log(rv(63).clip(lower=1e-4)),
        "lmkt21": pd.DataFrame({c: lmkt for c in px.columns}),
        "abs_ret1": lr.abs(),
        "ret_21d": np.log(px / px.shift(21)),
    }
    target = np.sqrt(ANN * r2.rolling(H).mean().shift(-(H + 1)))   # days t+2 .. t+22
    return feats, target


def build_table(px):
    feats, target = vol_wide(px)
    df = pd.concat({**{k: v.stack() for k, v in feats.items()}, "target": target.stack()}, axis=1)
    df.index.names = ["date", "ticker"]
    df = df.dropna(subset=list(feats)).reset_index()
    return df[df["date"] >= START].reset_index(drop=True)


def walk_forward(df):
    dates = np.sort(df["date"].unique())
    df["pos"] = df["date"].map(pd.Series(np.arange(len(dates)), index=dates))
    out = []
    for k, (tr, te) in enumerate(walk_forward_splits(len(dates), embargo=EMBARGO), 1):
        train = df[df["pos"].between(tr.start, tr.stop - 1) & df["target"].notna()]
        test = df[df["pos"].between(te.start, te.stop - 1) & df["target"].notna()]
        ytr = np.log(train["target"].clip(lower=1e-4))
        p = test[["date", "ticker", "target", "rv21", "ewma"]].copy()
        p["fold"] = k
        har = LinearRegression().fit(train[HAR], ytr)
        sm = np.mean(np.exp(ytr - har.predict(train[HAR])))           # smearing back-transform
        p["har"] = np.exp(har.predict(test[HAR])) * sm
        gbm = make_model().fit(train[FEATS], ytr)
        sm = np.mean(np.exp(ytr - gbm.predict(train[FEATS])))
        p["gbm"] = np.exp(gbm.predict(test[FEATS])) * sm
        out.append(p)
        print(f"  fold {k:>2}: train {len(train):>6,} rows, test {len(test):>5,} rows")
    return pd.concat(out, ignore_index=True)


def qlike(p, c):
    r = (p["target"] / p[c]) ** 2
    return r - np.log(r) - 1


def main():
    px = load_px()
    df = build_table(px)
    print(f"Rows: {len(df):,}  |  horizon {H}d, embargo {EMBARGO}d")
    p = walk_forward(df)
    p.to_parquet(ROOT / "data" / "processed" / "preds_vol.parquet", index=False)
    p["year"] = p["date"].dt.year
    models = ["rv21", "ewma", "har", "gbm"]
    names = {"rv21": "naive (21d)", "ewma": "EWMA", "har": "HAR", "gbm": "GBM"}

    lt = np.log(p["target"].clip(lower=1e-4))
    rows = {}
    for c in models:
        lf = np.log(p[c].clip(lower=1e-4))
        rows[names[c]] = {
            "QLIKE": qlike(p, c).mean(),
            "RMSE_vol": np.sqrt(((p["target"] - p[c]) ** 2).mean()),
            "R2_logvol": 1 - ((lt - lf) ** 2).sum() / ((lt - lt.mean()) ** 2).sum(),
        }
    tab = pd.DataFrame(rows).T
    tab["QLIKE_vs_naive"] = 1 - tab["QLIKE"] / tab.loc["naive (21d)", "QLIKE"]
    print(f"\n=== Out-of-sample {p['date'].min().date()} -> {p['date'].max().date()}, "
          f"{len(p):,} stock-days ===")
    print(tab.round(4).to_string())

    print("\n=== QLIKE by year (lower is better) ===")
    print(pd.DataFrame({names[c]: qlike(p, c).groupby(p["year"]).mean() for c in models}).round(4).to_string())

    log_run(
        experiment="vol_forecaster", run_name="vol_v1_h21",
        params={"horizon": H, "embargo": EMBARGO, "har_features": ",".join(HAR),
                "gbm_features": ",".join(FEATS), "loss": "QLIKE", "target": "realised_vol_t+2..t+22"},
        metrics={**{f"qlike_{c}": tab.loc[names[c], "QLIKE"] for c in models},
                 **{f"r2logvol_{c}": tab.loc[names[c], "R2_logvol"] for c in models}},
        artifacts=[ROOT / "data" / "processed" / "preds_vol.parquet"],
    )


if __name__ == "__main__":
    main()
