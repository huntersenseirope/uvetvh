# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Honest coverage check: distinct ANNUAL period-ends since 2015 per ticker and concept.
Income items must be full-year durations; balance-sheet items are point-in-time. 10-K forms only.

Run from repo root:  python -m backend.app.data.coverage_check
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FLOW = ["revenue", "operating_income", "net_income", "eps_diluted"]
STOCK = ["assets", "liabilities", "equity"]
MUST_HAVE = ["revenue", "net_income", "assets", "equity"]


def main():
    allf = pd.read_parquet(ROOT / "data" / "processed" / "fundamentals_pit.parquet")
    f = allf[allf["form"].str.startswith("10-K") & (allf["end"] >= "2015-01-01")]
    flow = f[f["concept"].isin(FLOW) & (f["period"] == "FY")]
    stock = f[f["concept"].isin(STOCK) & (f["period"] == "instant")]
    cov = pd.concat([flow, stock]).groupby(["ticker", "concept"])["end"].nunique().unstack(fill_value=0)
    cov = cov.reindex(index=sorted(allf["ticker"].unique()), columns=FLOW + STOCK, fill_value=0).astype(int)

    weak = cov[(cov[MUST_HAVE] < 8).any(axis=1)]
    print(f"Tickers with all four key concepts covered (>= 8 annual period-ends since 2015): "
          f"{len(cov) - len(weak)} of {len(cov)}")
    print(f"\nTickers with a gap in revenue / net_income / assets / equity: {len(weak)}")
    if len(weak):
        print(weak.to_string())


if __name__ == "__main__":
    main()
