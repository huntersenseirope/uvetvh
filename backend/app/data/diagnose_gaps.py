# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Targeted diagnostics for the remaining coverage gaps (read-only).

Run from repo root:  python -m backend.app.data.diagnose_gaps
Research / paper trading only. Not financial advice.
"""
import collections
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "edgar" / "companyfacts"
FORMS = {"10-K", "10-K/A"}
PARENT = "StockholdersEquity"
TOTAL = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"


def load(t):
    return json.loads((RAW / f"{t}.json").read_text(encoding="utf-8"))


def annual_values(node, flow):
    """{period end: value} for annual 10-K facts since 2015 (latest filing wins)."""
    best = {}
    for it in node.get("units", {}).get("USD", []):
        if it.get("form") not in FORMS or it["end"] < "2015-01-01":
            continue
        if flow:
            if "start" not in it:
                continue
            days = (pd.Timestamp(it["end"]) - pd.Timestamp(it["start"])).days
            if not 350 <= days <= 380:
                continue
        elif "start" in it:
            continue
        if it["end"] not in best or it["filed"] > best[it["end"]][0]:
            best[it["end"]] = (it["filed"], it["val"])
    return {k: v[1] for k, v in best.items()}


def show(t, tags, flow):
    us = load(t).get("facts", {}).get("us-gaap", {})
    print(f"\n{t}")
    for tag in tags:
        vals = annual_values(us.get(tag, {}), flow)
        last = max(vals) if vals else "-"
        print(f"   {len(vals):>2} annual period-ends, latest {last:<10}  {tag}")


def main():
    print("=== XOM overview ===")
    obj = load("XOM")
    print(obj.get("entityName"), "| CIK", obj.get("cik"))
    forms, ends = collections.Counter(), []
    for tax, tags in obj.get("facts", {}).items():
        print(f"   taxonomy {tax}: {len(tags)} tags")
        for node in tags.values():
            for items in node.get("units", {}).values():
                for it in items:
                    forms[it.get("form")] += 1
                    ends.append(it["end"])
    print("   forms:", forms.most_common(8))
    if ends:
        print("   period ends:", min(ends), "->", max(ends))
    print("   'Assets' tag present:", "Assets" in obj.get("facts", {}).get("us-gaap", {}))

    print("\n=== WFC: candidate revenue building blocks (annual) ===")
    show("WFC", ["Revenues", "RevenuesNetOfInterestExpense", "NoninterestIncome",
                 "InterestIncomeExpenseNet", "InterestAndDividendIncomeOperating", "InterestExpense"], True)

    print("\n=== AVGO: net income candidates (annual) ===")
    show("AVGO", ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
                  "IncomeLossFromContinuingOperations"], True)

    print("\n=== Equity: parent-only vs total (incl. non-controlling), all companies ===")
    cfg = yaml.safe_load(open(ROOT / "configs" / "universe.yaml"))
    rows, n = [], 0
    for t in [x for g in cfg["tickers"].values() for x in g]:
        us = load(t).get("facts", {}).get("us-gaap", {})
        a = annual_values(us.get(PARENT, {}), False)
        b = annual_values(us.get(TOTAL, {}), False)
        common = [e for e in set(a) & set(b) if b[e]]
        if not common:
            continue
        n += 1
        diff = max(abs(b[e] - a[e]) / abs(b[e]) for e in common)
        if diff > 0.02:
            rows.append((t, len(common), diff))
    print(f"Companies reporting both definitions: {n}")
    print("Max relative difference above 2%:" if rows else "None above 2%.")
    for t, k, d in sorted(rows, key=lambda r: -r[2]):
        print(f"   {t:<6} {k:>2} shared year-ends, max difference {d:.1%}")


if __name__ == "__main__":
    main()
