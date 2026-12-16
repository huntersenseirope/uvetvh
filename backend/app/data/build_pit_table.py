# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Build the point-in-time fundamentals table from raw EDGAR company facts.

Reads every raw file for a ticker (TICKER.json plus TICKER__CIK*.json for predecessor registrants),
applies the one-definition-per-company rule (D-030), saves the table and prints the honest coverage.
Run from repo root:  python -m backend.app.data.build_pit_table
Research / paper trading only. Not financial advice.
"""
import json
from pathlib import Path

import pandas as pd
import yaml

from backend.app.data import coverage_check
from backend.app.data.pit_facts import CONCEPTS, asof, facts_from_json, one_definition_per_company

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "edgar" / "companyfacts"
OUT = ROOT / "data" / "processed" / "fundamentals_pit.parquet"


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "universe.yaml"))
    tickers = [t for g in cfg["tickers"].values() for t in g]
    parts, missing = [], []
    for t in tickers:
        files = sorted(RAW.glob(f"{t}.json")) + sorted(RAW.glob(f"{t}__*.json"))
        if not files:
            missing.append(t)
            continue
        parts.append(pd.concat([facts_from_json(t, json.loads(f.read_text(encoding="utf-8")))
                                for f in files], ignore_index=True))
    facts = pd.concat(parts, ignore_index=True)
    facts, chosen = one_definition_per_company(facts)
    facts.to_parquet(OUT, index=False)
    print(f"Saved {len(facts):,} facts for {facts['ticker'].nunique()} tickers to {OUT}")
    print(f"Filing dates: {facts['filed'].min().date()} -> {facts['filed'].max().date()}")
    if missing:
        print(f"Missing raw files for: {missing}")

    off = [(t, c, tag) for (t, c), tag in sorted(chosen.items()) if tag != CONCEPTS[c][0]]
    print(f"\nCompanies where the chosen tag is not the first-priority tag: {len(off)}")
    for t, c, tag in off:
        print(f"   {t:<5} {c:<10} -> {tag}")

    print("\nSpot checks (latest FY net income known before the date):")
    for t, d in [("AAPL", "2020-06-30"), ("NVDA", "2020-06-30"), ("JPM", "2020-06-30"),
                 ("XOM", "2020-06-30"), ("XOM", "2021-06-30")]:
        r = asof(facts, t, "net_income", d, "FY")
        if r is None:
            print(f"  {t} before {d}: nothing found")
        else:
            print(f"  {t} before {d}: period ended {r['end'].date()}, filed {r['filed'].date()}, "
                  f"value {r['val']:,.0f}")

    print("\n=== Honest coverage (coverage_check) ===")
    coverage_check.main()


if __name__ == "__main__":
    main()
