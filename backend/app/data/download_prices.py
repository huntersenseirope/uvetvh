"""Download daily prices for the universe and save one raw Parquet file.

Run from the repo root:  python backend/app/data/download_prices.py
Research / paper trading only. Not financial advice.
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parents[3]          # repo root
CONFIG = ROOT / "configs" / "universe.yaml"
OUT_FILE = ROOT / "data" / "raw" / "prices_daily.parquet"


def load_universe():
    cfg = yaml.safe_load(open(CONFIG))
    tickers = [t for group in cfg["tickers"].values() for t in group]
    return tickers, cfg["start_date"]


def download(tickers, start):
    # auto_adjust=False keeps BOTH close and adj_close columns
    return yf.download(
        tickers, start=start, auto_adjust=False,
        group_by="ticker", progress=True, threads=True,
    )


def to_long(raw, tickers):
    """Turn the wide download into one tidy table: one row per (date, ticker)."""
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            print(f"WARNING: no data returned for {t}")
            continue
        sub = raw[t].dropna(how="all").copy()
        sub["ticker"] = t
        sub.index.name = "date"
        frames.append(sub.reset_index())
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df["downloaded_at"] = datetime.now(timezone.utc).isoformat()  # data lineage
    return df


def main():
    tickers, start = load_universe()
    print(f"Downloading {len(tickers)} tickers from {start} ...")
    df = to_long(download(tickers, start), tickers)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)
    print(f"\nSaved {len(df):,} rows to {OUT_FILE}")

    summary = df.groupby("ticker")["date"].agg(rows="count", first="min", last="max")
    print(summary.to_string())


if __name__ == "__main__":
    main()
