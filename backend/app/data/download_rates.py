"""Download the 3-month T-bill yield (annual %) as the cash rate.

Run from repo root:  python -m backend.app.data.download_rates
Order tried: (1) FRED DTB3 direct, (2) manual file data/raw/DTB3.csv, (3) Yahoo ^IRX.
The column is always called dtb3 (annual %); the 'source' column records where it came from.
Research / paper trading only. Not financial advice.
"""
import io
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[3]
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
MANUAL = ROOT / "data" / "raw" / "DTB3.csv"
OUT = ROOT / "data" / "raw" / "rf_dtb3.parquet"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "text/csv,*/*"}


def parse_fred_csv(text):
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["date", "dtb3"]                       # FRED has renamed the first column over time
    df["date"] = pd.to_datetime(df["date"])
    df["dtb3"] = pd.to_numeric(df["dtb3"], errors="coerce")   # "." marks holidays
    return df.dropna()


def from_fred():
    req = urllib.request.Request(URL, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return parse_fred_csv(r.read().decode("utf-8")), "FRED DTB3 (download)"


def from_manual():
    if not MANUAL.exists():
        raise FileNotFoundError(MANUAL)
    return parse_fred_csv(MANUAL.read_text(encoding="utf-8")), "FRED DTB3 (manual file)"


def from_yahoo():
    raw = yf.download("^IRX", start="2016-01-01", auto_adjust=False, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    df = close.dropna().rename("dtb3").rename_axis("date").reset_index()
    df["date"] = pd.to_datetime(df["date"])
    return df, "Yahoo ^IRX (13-week T-bill yield)"


def main():
    df, source = None, None
    for name, fn in [("FRED", from_fred), ("manual file", from_manual), ("Yahoo", from_yahoo)]:
        try:
            df, source = fn()
            print(f"Source used: {source}")
            break
        except Exception as e:
            print(f"{name} failed: {type(e).__name__}: {str(e)[:80]}")
    if df is None or df.empty:
        raise SystemExit("No source worked. Paste the messages above.")

    df = df[df["date"] >= "2016-01-01"].reset_index(drop=True)
    assert df["dtb3"].between(-0.5, 15).all(), "Yield values look wrong (should be % per year, 0-15)"
    df["source"] = source
    df["downloaded_at"] = datetime.now(timezone.utc).isoformat()
    df.to_parquet(OUT, index=False)
    print(f"Saved {len(df):,} rows to {OUT}")
    print(f"Range: {df['date'].min().date()} -> {df['date'].max().date()}")
    print("\nAverage yield by year (annual %):")
    print(df.groupby(df["date"].dt.year)["dtb3"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
