# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""First ML model: boosted trees that rank stocks by expected 5-day return.

Run from repo root:  python -m backend.app.ml.lgbm_forecaster
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.app.backtest.engine import metrics, month_end_dates, run_backtest
from backend.app.backtest.run_baselines import ew_buy_and_hold, ew_monthly, load, momentum_top10
from backend.app.backtest.splits import walk_forward_splits
from backend.app.ml.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "docs" / "figures"
FEATS = ["ret_1d", "ret_5d", "ret_21d", "ret_63d", "mom_6_1", "mom_12_1",
         "vol_21d", "vol_63d", "dist_high_252", "volume_ratio_21"]
X_COLS = [f"{c}_rk" for c in FEATS]

try:
    from lightgbm import LGBMRegressor

    MODEL_NAME = "LightGBM"

    def make_model():
        return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15,
                             min_child_samples=500, subsample=0.7, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=5.0, random_state=42, verbose=-1)
except ImportError:  # fallback if LightGBM is not installed
    from sklearn.ensemble import HistGradientBoostingRegressor

    MODEL_NAME = "sklearn HistGradientBoosting"

    def make_model():
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                                             min_samples_leaf=500, l2_regularization=5.0,
                                             random_state=42)


def prepare():
    df = pd.read_parquet(ROOT / "data" / "processed" / "features_daily.parquet")
    df["date"] = pd.to_datetime(df["date"])
    ranks = df.groupby("date")[FEATS].rank(pct=True) - 0.5      # rank across the 50 stocks, per day
    ranks.columns = X_COLS
    df = pd.concat([df, ranks], axis=1)
    df["y"] = df.groupby("date")["fwd_ret_5d"].rank(pct=True) - 0.5   # target: rank of future return
    return df


def walk_forward_predict(df):
    dates = np.sort(df["date"].unique())
    out = []
    for k, (tr, te) in enumerate(walk_forward_splits(len(dates)), 1):
        train = df[df["date"].isin(dates[tr.start:tr.stop]) & df["y"].notna()]
        test = df[df["date"].isin(dates[te.start:te.stop])]
        model = make_model().fit(train[X_COLS], train["y"])
        p = test[["date", "ticker"]].copy()
        p["pred"] = model.predict(test[X_COLS])
        p["fold"] = k
        out.append(p)
        print(f"  fold {k:>2}: trained on {len(train):>6,} rows, predicted {len(test):>5,} rows")
    return pd.concat(out, ignore_index=True)


def daily_ic(df, col, target="fwd_ret_5d"):
    """Rank correlation between a signal and the future 5-day return, one value per day."""
    res = {}
    for d, g in df.dropna(subset=[col, target]).groupby("date"):
        res[d] = g[col].corr(g[target], method="spearman")
    return pd.Series(res)


def ic_summary(ic):
    s5 = ic.iloc[::5]   # every 5th day: non-overlapping labels, honest t-stat
    return {"mean_IC": ic.mean(), "IC_std": ic.std(), "ICIR": ic.mean() / ic.std(),
            "hit_rate": (ic > 0).mean(), "t_stat": s5.mean() / (s5.std() / np.sqrt(len(s5)))}


def weights_from_preds(preds, px, rebalance_dates, k=10):
    pw = preds.pivot(index="date", columns="ticker", values="pred").reindex(px.index)
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in rebalance_dates:
        s = pw.loc[d].dropna()
        row = pd.Series(0.0, index=px.columns)
        row[s.nlargest(k).index] = 1 / k
        w.loc[d] = row
    return w


def main():
    print(f"Model: {MODEL_NAME}")
    df = prepare()
    preds = walk_forward_predict(df)
    preds.to_parquet(ROOT / "data" / "processed" / "preds_gbm.parquet", index=False)

    oos = df.merge(preds, on=["date", "ticker"])
    print(f"\nOut-of-sample: {oos['date'].min().date()} -> {oos['date'].max().date()}")

    print("\n=== Information Coefficient vs next-5-day return (out-of-sample dates) ===")
    rows = {"MODEL": ic_summary(daily_ic(oos, "pred"))}
    for f in FEATS:
        rows[f] = ic_summary(daily_ic(oos, f))
    print(pd.DataFrame(rows).T.sort_values("mean_IC", ascending=False).round(4).to_string())

    ic = daily_ic(oos, "pred")
    fold_of = preds.drop_duplicates("date").set_index("date")["fold"].reindex(ic.index)
    print("\nMean IC per fold:")
    print(ic.groupby(fold_of).mean().round(4).to_string())

    # Backtest every strategy on the SAME out-of-sample window
    start = oos["date"].min()
    px, mom = load()
    px, mom = px.loc[start:], mom.loc[start:]
    weekly, monthly = px.index[::5], month_end_dates(px.index)
    strategies = {
        "EW buy-and-hold": ew_buy_and_hold(px),
        "EW monthly rebalance": ew_monthly(px),
        "Momentum top-10 monthly": momentum_top10(px, mom),
        "ML top-10 monthly": weights_from_preds(preds, px, monthly),
        "ML top-10 weekly": weights_from_preds(preds, px, weekly),
    }
    results = {n: run_backtest(px, w) for n, w in strategies.items()}
    print("\n=== Backtest, same window, 10 bps cost ===")
    print(pd.DataFrame({n: metrics(r) for n, r in results.items()}).T.round(3).to_string())

    print("\n=== Cost sensitivity: ML top-10 weekly ===")
    for bps in [0, 5, 10, 25, 50]:
        m = metrics(run_backtest(px, strategies["ML top-10 weekly"], cost_bps=bps, slippage_bps=0))
        print(f"  {bps:>3} bps  Sharpe {m['Sharpe']:.3f}   CAGR {m['CAGR']:.3%}")

    plt.figure(figsize=(10, 5))
    for n, r in results.items():
        r["nav"].plot(label=n)
    plt.yscale("log"); plt.legend(); plt.title("ML vs baselines, out-of-sample, net of costs")
    plt.savefig(FIG / "07_ml_vs_baselines.png", dpi=120, bbox_inches="tight")
    print(f"\nSaved {FIG / '07_ml_vs_baselines.png'}")
    
    
    ic_s = ic_summary(ic)
    gross = metrics(run_backtest(px, strategies["ML top-10 weekly"], cost_bps=0, slippage_bps=0))
    wk, mo = metrics(results["ML top-10 weekly"]), metrics(results["ML top-10 monthly"])
    log_run(
        experiment="gbm_forecaster",
        run_name="gbm_v1_rank5d_top10",
        params={**make_model().get_params(), "target": "cs_rank_fwd_ret_5d",
                "features": ",".join(FEATS), "min_train": 756, "test_len": 126,
                "embargo": 10, "cost_bps_total": 10},
        metrics={"ic_mean": ic_s["mean_IC"], "ic_t_stat": ic_s["t_stat"], "icir": ic_s["ICIR"],
                 "sharpe_weekly_net": wk["Sharpe"], "sharpe_weekly_gross": gross["Sharpe"],
                 "sharpe_monthly_net": mo["Sharpe"], "turnover_weekly_per_yr": wk["Turnover_per_yr"],
                 "sharpe_ew_monthly_net": metrics(results["EW monthly rebalance"])["Sharpe"]},
        artifacts=[FIG / "07_ml_vs_baselines.png",
                   ROOT / "data" / "processed" / "preds_gbm.parquet"],
    )


if __name__ == "__main__":
    main()


