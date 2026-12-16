"""Market regime detection: 3-state Gaussian HMM, walk-forward, FILTERED probabilities only.

Run from repo root:  python -m backend.app.ml.regime_hmm
Research / paper trading only. Not financial advice.

LOOKAHEAD RULE: hmmlearn's predict_proba returns SMOOTHED probabilities (they use the whole
sequence, including the future). We never use them. filtered_probs() runs the forward
algorithm, so the probability at day t uses only data up to the close of day t.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

from backend.app.backtest.splits import walk_forward_splits
from backend.app.ml.tracking import log_run

logging.getLogger("hmmlearn").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[3]
START = "2017-01-03"
N_STATES = 3
NAMES = ["p_calm", "p_normal", "p_turb"]
H = 21


def load_px():
    raw = pd.read_parquet(ROOT / "data" / "raw" / "prices_daily.parquet",
                          columns=["date", "ticker", "adj_close"])
    raw["date"] = pd.to_datetime(raw["date"])
    return raw.pivot(index="date", columns="ticker", values="adj_close").sort_index().loc[START:]


def market_features(px):
    """Equal-weight market return and log 10-day realised vol. Row t uses data up to t only."""
    mkt = np.log(px).diff().mean(axis=1)
    lrv10 = np.log(np.sqrt(252 * (mkt ** 2).rolling(10).mean()).clip(lower=1e-4))
    return pd.DataFrame({"mkt_ret": mkt, "lrv10": lrv10})


def fit_hmm(X, seeds=(0, 1, 2, 3, 4)):
    best = None
    for s in seeds:
        m = GaussianHMM(n_components=N_STATES, covariance_type="full",
                        n_iter=300, tol=1e-4, random_state=s)
        try:
            m.fit(X)
            ll = m.score(X)
        except Exception:
            continue
        if best is None or ll > best[0]:
            best = (ll, m)
    return best[1]


def filtered_probs(model, X):
    """Forward algorithm: P(state at t | data up to t). Columns follow the model's own state order."""
    n = model.n_components
    logb = np.column_stack([
        multivariate_normal(model.means_[k], model.covars_[k], allow_singular=True).logpdf(X)
        for k in range(n)])
    b = np.exp(logb - logb.max(axis=1, keepdims=True))   # scaling per day does not change results
    alpha = np.zeros((len(X), n))
    prev = model.startprob_
    for t in range(len(X)):
        a = (prev if t == 0 else prev @ model.transmat_) * b[t]
        alpha[t] = a / a.sum()
        prev = alpha[t]
    return alpha


def walk_forward(px, feat):
    out = []
    for k, (tr, te) in enumerate(walk_forward_splits(len(px)), 1):
        Xtr = feat.iloc[tr.start:tr.stop].dropna().values
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)             # scaling from TRAIN data only
        model = fit_hmm((Xtr - mu) / sd)
        order = np.argsort([model.covars_[j][0, 0] for j in range(N_STATES)])   # calm -> turbulent
        f_all = feat.iloc[:te.stop].dropna()                    # all data up to the end of the test block
        probs = filtered_probs(model, (f_all.values - mu) / sd)[:, order]
        p = pd.DataFrame(probs, index=f_all.index, columns=NAMES).reindex(px.index[te.start:te.stop])
        p["fold"] = k
        out.append(p)
        v = [np.sqrt(252 * model.covars_[j][0, 0]) * sd[0] for j in order]
        print(f"  fold {k:>2}: train rows {len(Xtr):>5,} | state vol (ann.): "
              f"calm {v[0]:.0%} / normal {v[1]:.0%} / turbulent {v[2]:.0%}")
    return pd.concat(out)


def main():
    px = load_px()
    feat = market_features(px)
    print(f"Fitting walk-forward HMMs ({N_STATES} states)...")
    p = walk_forward(px, feat)
    p.rename_axis("date").reset_index().to_parquet(
        ROOT / "data" / "processed" / "preds_regime.parquet", index=False)

    mkt = feat["mkt_ret"]
    d = p.copy()
    d["state"] = d[NAMES].values.argmax(axis=1)
    d["fwd_vol"] = np.sqrt(252 * (mkt ** 2).rolling(H).mean().shift(-(H + 1))).reindex(d.index)
    d["fwd_ret"] = mkt.shift(-2).reindex(d.index)               # day t+2: first day a decision at t earns
    d["rv21"] = np.sqrt(252 * (mkt ** 2).rolling(H).mean()).reindex(d.index)
    dd = d.dropna(subset=["fwd_vol", "fwd_ret"])

    tab = dd.groupby("state").agg(days=("fwd_ret", "size"), next21d_vol=("fwd_vol", "mean"),
                                  next_day_ann_ret=("fwd_ret", lambda s: s.mean() * 252))
    tab["share"] = tab["days"] / tab["days"].sum()
    tab.index = [["calm", "normal", "turbulent"][i] for i in tab.index]
    print(f"\n=== Out-of-sample {p.index.min().date()} -> {p.index.max().date()}: "
          f"what each regime predicts about the NEXT days ===")
    print(tab[["share", "days", "next21d_vol", "next_day_ann_ret"]].round(3).to_string())

    c1 = dd["p_turb"].corr(dd["fwd_vol"], method="spearman")
    c2 = dd["rv21"].corr(dd["fwd_vol"], method="spearman")
    print(f"\nSpearman corr with next-21d market vol: P(turbulent) {c1:.3f} | trailing 21d vol {c2:.3f}")

    # How fast did it spot March 2020, and when did it let go?
    nav = np.exp(mkt.cumsum())
    win = nav.loc["2020-01-06":"2020-03-31"]
    peak, trough = win.idxmax(), win.loc[win.idxmax():].idxmin()
    after = p.loc[peak:, "p_turb"]
    flag = after[after > 0.5]
    print(f"\n=== Covid check (equal-weight market) ===")
    print(f"Peak {peak.date()} -> trough {trough.date()}: {nav[trough] / nav[peak] - 1:.1%}")
    lag = np.nan
    if len(flag):
        f = flag.index[0]
        lag = (f - peak).days
        print(f"P(turbulent) first above 50% on {f.date()} ({lag} calendar days after the peak), "
              f"market already {nav[f] / nav[peak] - 1:.1%} from the peak")
        rel = p.loc[trough:, "p_turb"]
        back = rel[rel < 0.5]
        if len(back):
            b = back.index[0]
            print(f"P(turbulent) back below 50% on {b.date()}: market {nav[b] / nav[trough] - 1:+.1%} "
                  f"above the trough, {nav[b] / nav[peak] - 1:+.1%} vs the old peak")
    else:
        print("P(turbulent) never exceeded 50% around the crash.")

    log_run(
        experiment="regime_hmm", run_name="hmm_v1_3state",
        params={"n_states": N_STATES, "features": "mkt_ret,lrv10", "restarts": 5,
                "covariance": "full", "probabilities": "filtered_forward_only", "horizon": H},
        metrics={**{f"next21d_vol_{n}": tab.loc[n, "next21d_vol"] for n in tab.index},
                 "share_turbulent": float(tab.loc["turbulent", "share"]) if "turbulent" in tab.index else 0.0,
                 "spearman_pturb_vs_fwdvol": c1, "spearman_rv21_vs_fwdvol": c2,
                 **({"covid_detection_lag_days": float(lag)} if not np.isnan(lag) else {})},
        artifacts=[ROOT / "data" / "processed" / "preds_regime.parquet"],
    )


if __name__ == "__main__":
    main()
