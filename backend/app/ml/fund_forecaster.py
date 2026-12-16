"""Do point-in-time fundamentals add anything to the price-based return model? (D-032, pre-registered)

Run from repo root:  python -m backend.app.ml.fund_forecaster   (about 2 minutes)
Same target, folds, embargo, model settings and rows as gbm_v1. Model B only adds 5 ranked fundamentals.
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.backtest.splits import walk_forward_splits
from backend.app.data.fund_features import FUND_COLS
from backend.app.ml.lgbm_forecaster import FEATS, daily_ic, ic_summary, make_model
from backend.app.ml.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]


def prepare():
    df = pd.read_parquet(ROOT / "data" / "processed" / "features_daily.parquet")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    fund = pd.read_parquet(ROOT / "data" / "processed" / "fundamental_features_daily.parquet",
                           columns=["date", "ticker"] + FUND_COLS)
    fund["date"] = pd.to_datetime(fund["date"]).astype("datetime64[ns]")
    n = len(df)
    df = df.merge(fund, on=["date", "ticker"], how="left")
    assert len(df) == n, "merge changed the number of rows"
    pr = df.groupby("date")[FEATS].rank(pct=True) - 0.5
    pr.columns = [f"{c}_rk" for c in FEATS]
    fr = df.groupby("date")[FUND_COLS].rank(pct=True) - 0.5
    fr.columns = [f"{c}_rk" for c in FUND_COLS]
    df = pd.concat([df, pr, fr], axis=1)
    df["y"] = df.groupby("date")["fwd_ret_5d"].rank(pct=True) - 0.5
    return df, list(pr.columns), list(fr.columns)


def walk_forward(df, xa, xb):
    dates = np.sort(df["date"].unique())
    out = []
    for k, (tr, te) in enumerate(walk_forward_splits(len(dates)), 1):
        train = df[df["date"].isin(dates[tr.start:tr.stop]) & df["y"].notna()]
        test = df[df["date"].isin(dates[te.start:te.stop])]
        p = test[["date", "ticker"]].copy()
        p["pred_a"] = make_model().fit(train[xa], train["y"]).predict(test[xa])
        p["pred_b"] = make_model().fit(train[xb], train["y"]).predict(test[xb])
        p["fold"] = k
        out.append(p)
        print(f"  fold {k:>2} done")
    return pd.concat(out, ignore_index=True)


def main():
    df, xa, xb = prepare()
    p = walk_forward(df, xa, xb)
    p.to_parquet(ROOT / "data" / "processed" / "preds_fund.parquet", index=False)
    oos = df.merge(p, on=["date", "ticker"])
    print(f"\nOut-of-sample: {oos['date'].min().date()} -> {oos['date'].max().date()}")

    ic_a, ic_b = daily_ic(oos, "pred_a"), daily_ic(oos, "pred_b")
    diff = (ic_b - ic_a).dropna()
    sa, sb, sd = ic_summary(ic_a), ic_summary(ic_b), ic_summary(diff)
    tab = pd.DataFrame({"A: price only": sa, "B: price + fundamentals": sb, "B - A (paired)": sd}).T
    print("\n=== Information coefficient vs next-5-day return ===")
    print(tab[["mean_IC", "IC_std", "ICIR", "t_stat"]].round(4).to_string())

    single = {c: ic_summary(daily_ic(oos, c)) for c in FUND_COLS}
    print("\n=== Each fundamental feature on its own (raw values, daily rank IC) ===")
    print(pd.DataFrame(single).T[["mean_IC", "ICIR", "t_stat"]].round(4).to_string())

    fold_of = p.drop_duplicates("date").set_index("date")["fold"].reindex(ic_a.index)
    print("\n=== Mean IC per fold ===")
    print(pd.DataFrame({"A": ic_a.groupby(fold_of).mean(), "B": ic_b.groupby(fold_of).mean()}).round(4).to_string())

    best = max(single, key=lambda c: abs(single[c]["t_stat"]))
    mx = abs(single[best]["t_stat"])
    print("\n=== Pre-registered hypotheses (D-032) ===")
    print(f"H6 (|paired t| < 2): t = {sd['t_stat']:.2f} -> {'PASS' if abs(sd['t_stat']) < 2 else 'FAIL'}")
    print(f"H7 (no single feature |t| >= 2.6): max |t| = {mx:.2f} ({best}) -> {'PASS' if mx < 2.6 else 'FAIL'}")
    print(f"H8 (A reproduces gbm_v1 IC 0.0169 within 0.001): {sa['mean_IC']:.4f} -> "
          f"{'PASS' if abs(sa['mean_IC'] - 0.0169) <= 0.001 else 'FAIL'}")

    log_run(
        experiment="fund_forecaster", run_name="fund_v1",
        params={**make_model().get_params(), "price_features": ",".join(FEATS),
                "fund_features": ",".join(FUND_COLS), "target": "cs_rank_fwd_ret_5d",
                "embargo": 10, "preregistered": "D-032"},
        metrics={"ic_a": sa["mean_IC"], "ic_b": sb["mean_IC"], "ic_diff": sd["mean_IC"],
                 "ic_diff_t": sd["t_stat"], "ic_a_t": sa["t_stat"], "ic_b_t": sb["t_stat"],
                 **{f"ic_{c}": single[c]["mean_IC"] for c in FUND_COLS},
                 **{f"t_{c}": single[c]["t_stat"] for c in FUND_COLS}},
        artifacts=[ROOT / "data" / "processed" / "preds_fund.parquet"],
    )


if __name__ == "__main__":
    main()
