# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Point-in-time fundamental features from annual 10-K filings (D-032).

Each ratio is built INSIDE one filing (same fiscal year for numerator and denominator).
On a given day we use the newest 10-K filed STRICTLY BEFORE that day (never the same day);
a late amendment of an older year never replaces newer information.

Run from repo root:  python -m backend.app.data.fund_features
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PIT = ROOT / "data" / "processed" / "fundamentals_pit.parquet"
DAILY = ROOT / "data" / "processed" / "features_daily.parquet"
OUT = ROOT / "data" / "processed" / "fundamental_features_daily.parquet"
FUND_COLS = ["net_margin", "roe", "roa", "leverage", "rev_growth"]


def _val(g, concept, end):
    x = g[(g["concept"] == concept) & (g["end"] == end)]
    return np.nan if x.empty else float(x.sort_values("prio").iloc[0]["val"])


def _ratio(a, b):
    return a / b if (pd.notna(a) and pd.notna(b) and b > 0) else np.nan


def annual_snapshots(facts):
    """One row per 10-K filing: the filing's fiscal year end, filing date and the five ratios."""
    k = facts[facts["form"].isin(["10-K", "10-K/A"]) & facts["period"].isin(["FY", "instant"])]
    k = k.dropna(subset=["accn"])
    rows = []
    for (t, accn), g in k.groupby(["ticker", "accn"]):
        end = g["end"].max()
        rev, ni = _val(g, "revenue", end), _val(g, "net_income", end)
        assets, eq = _val(g, "assets", end), _val(g, "equity", end)
        prev = g[(g["concept"] == "revenue") & ((end - g["end"]).dt.days.between(350, 380))]
        prev_rev = np.nan if prev.empty else float(prev.sort_values("prio").iloc[0]["val"])
        growth = rev / prev_rev - 1 if (pd.notna(rev) and pd.notna(prev_rev) and prev_rev > 0) else np.nan
        rows.append({"ticker": t, "accn": accn, "end": end, "filed": g["filed"].max(),
                     "net_margin": _ratio(ni, rev), "roe": _ratio(ni, eq), "roa": _ratio(ni, assets),
                     "leverage": _ratio(assets, eq), "rev_growth": growth})
    return pd.DataFrame(rows)


def pit_join(daily, snaps, cols=FUND_COLS):
    """Attach to each (date, ticker) the newest snapshot filed strictly before that date."""
    parts = []
    for _, g in snaps.sort_values(["filed", "end"]).groupby("ticker"):
        parts.append(g[g["end"] >= g["end"].cummax()])      # drop amendments of older fiscal years
    s = pd.concat(parts)[["ticker", "filed", "end"] + list(cols)]
    s = s.rename(columns={"filed": "fund_filed", "end": "fund_end"})
    s["ticker"] = s["ticker"].astype(str)
    s["fund_filed"] = pd.to_datetime(s["fund_filed"]).astype("datetime64[ns]")
    s["_key"] = s["fund_filed"]
    left = daily.copy()
    left["ticker"] = left["ticker"].astype(str)
    left["date"] = pd.to_datetime(left["date"]).astype("datetime64[ns]")
    out = pd.merge_asof(left.sort_values("date"), s.sort_values("_key"), left_on="date",
                        right_on="_key", by="ticker", allow_exact_matches=False)
    return out.drop(columns="_key")


def main():
    facts = pd.read_parquet(PIT)
    snaps = annual_snapshots(facts)
    print(f"Annual snapshots: {len(snaps):,} filings for {snaps['ticker'].nunique()} tickers")

    daily = pd.read_parquet(DAILY, columns=["date", "ticker"])
    out = pit_join(daily, snaps)
    nn = out["fund_filed"].notna()
    assert (out.loc[nn, "fund_filed"] < out.loc[nn, "date"]).all(), "LOOKAHEAD: a filing date is not before its row date"
    out["fund_age_days"] = (out["date"] - pd.to_datetime(out["fund_end"])).dt.days
    out.to_parquet(OUT, index=False)
    print(f"Saved {len(out):,} rows to {OUT}  (lookahead assertion passed)")

    cov = out.groupby(out["date"].dt.year)[FUND_COLS].apply(lambda g: g.notna().mean())
    print("\nShare of rows with a value, by year:")
    print(cov.round(2).to_string())

    age = out["fund_age_days"].dropna()
    print(f"\nAge of the fundamentals used (days since fiscal year end): median {age.median():.0f}, "
          f"90th percentile {age.quantile(0.9):.0f}, max {age.max():.0f}")
    print("\nFeature quantiles (1%, 50%, 99%):")
    print(out[FUND_COLS].quantile([0.01, 0.5, 0.99]).round(3).to_string())

    print("\nSpot checks on 2020-06-30:")
    for t in ["AAPL", "NVDA", "JPM"]:
        r = out[(out["ticker"] == t) & (out["date"] == "2020-06-30")]
        print(r[["ticker", "fund_end", "fund_filed"] + FUND_COLS].round(3).to_string(index=False, header=(t == "AAPL")))


if __name__ == "__main__":
    main()
