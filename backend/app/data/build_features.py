"""Build lookahead-safe features and targets from raw prices.

Run from repo root:  python backend/app/data/build_features.py
Research / paper trading only. Not financial advice.

TIMING CONVENTION (important):
  * A row dated t holds features known at the CLOSE of day t.
  * We decide after the close of t and trade at the close of t+1 (one-day delay).
  * So the target return starts at t+1:  fwd_ret_5d = log(P[t+6] / P[t+1]).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "prices_daily.parquet"
OUT = ROOT / "data" / "processed" / "features_daily.parquet"
ANN = np.sqrt(252)  # annualise daily volatility


def load_wide():
    """Raw long table -> two wide tables (rows = dates, columns = tickers)."""
    df = pd.read_parquet(RAW)
    df["date"] = pd.to_datetime(df["date"])
    px = df.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    volume = df.pivot(index="date", columns="ticker", values="volume").sort_index()
    return px, volume

def clean_volume(volume, min_frac=0.05, window=21):
    """Flag vendor glitches: a day below 5% of the trailing median (past data only)
    is replaced by the previous day's volume. Raw data on disk is never changed."""
    med = volume.rolling(window, min_periods=10).median().shift(1)
    bad = volume < min_frac * med
    return volume.mask(bad).ffill(), bad

def compute_features(px, volume):
    """Every feature at row t uses ONLY data up to and including day t."""
    volume, _ = clean_volume(volume)
    lr = np.log(px).diff()  # daily log return
    return {
        "ret_1d": lr,
        "ret_5d": np.log(px / px.shift(5)),
        "ret_21d": np.log(px / px.shift(21)),
        "ret_63d": np.log(px / px.shift(63)),
        # classic momentum: skip the most recent month (short-term reversal effect)
        "mom_6_1": np.log(px.shift(21) / px.shift(126)),
        "mom_12_1": np.log(px.shift(21) / px.shift(252)),
        "vol_21d": lr.rolling(21).std() * ANN,
        "vol_63d": lr.rolling(63).std() * ANN,
        "dist_high_252": px / px.rolling(252).max() - 1,
        "volume_ratio_21": volume / volume.rolling(21).mean(),
    }


def compute_targets(px):
    """Future returns. These are the ONLY columns allowed to look forward."""
    return {
        "fwd_ret_1d": np.log(px.shift(-2) / px.shift(-1)),
        "fwd_ret_5d": np.log(px.shift(-6) / px.shift(-1)),
    }


def to_long(wide, name):
    w = wide.copy()
    w.index.name = "date"
    out = w.reset_index().melt(id_vars="date", var_name="ticker", value_name=name)
    return out.set_index(["date", "ticker"])[name]


def main():
    px, volume = load_wide()
    _, bad = clean_volume(volume)
    flagged = bad.stack()
    flagged = flagged[flagged]
    print("Volume glitches flagged:", len(flagged), [(str(d.date()), t) for d, t in flagged.index])
    feats = compute_features(px, volume)
    targs = compute_targets(px)

    table = pd.concat([to_long(w, n) for n, w in {**feats, **targs}.items()], axis=1)
    table = table.reset_index().sort_values(["ticker", "date"])

    # Drop warm-up rows (first ~252 days have no 12-month momentum yet)
    table = table.dropna(subset=list(feats)).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)

    usable = table.dropna(subset=list(targs))
    print(f"Saved {len(table):,} rows to {OUT}")
    print(f"Rows with a known target (usable for training): {len(usable):,}")
    print(f"Feature dates: {table['date'].min().date()} -> {table['date'].max().date()}")
    print(f"Training-usable dates end: {usable['date'].max().date()}  (last days have no future yet)")
    print("\nFeature summary:")
    print(table[list(feats) + list(targs)].describe().T[["mean", "std", "min", "max"]].round(4))


if __name__ == "__main__":
    main()
