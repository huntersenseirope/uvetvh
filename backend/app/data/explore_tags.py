"""Look inside the raw EDGAR files for the tags companies really use (read-only).

Run from repo root:  python -m backend.app.data.explore_tags
Research / paper trading only. Not financial advice.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "edgar" / "companyfacts"
FORMS = {"10-K", "10-K/A"}
PROBLEMS = {
    "AVGO": ["equity"], "CAT": ["net_income", "equity"], "GS": ["revenue"], "JNJ": ["equity"],
    "MA": ["net_income"], "MS": ["revenue"], "PG": ["equity"], "QCOM": ["equity"],
    "T": ["equity"], "UNH": ["equity"], "V": ["equity"], "VZ": ["equity"], "WFC": ["revenue"],
}
KEYWORDS = {"revenue": ["Revenue", "Sales"], "net_income": ["NetIncome", "ProfitLoss"],
            "equity": ["StockholdersEquity", "ShareholdersEquity"]}
FLOW = {"revenue", "net_income"}


def annual_ends(node, flow):
    ends = set()
    for unit, items in node.get("units", {}).items():
        if unit != "USD":
            continue
        for it in items:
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
            ends.add(it["end"])
    return ends


def main():
    for t, concepts in PROBLEMS.items():
        obj = json.loads((RAW / f"{t}.json").read_text(encoding="utf-8"))
        for c in concepts:
            rows = []
            for tax, tags in obj.get("facts", {}).items():
                if tax == "dei":
                    continue
                for tag, node in tags.items():
                    if any(k.lower() in tag.lower() for k in KEYWORDS[c]):
                        ends = annual_ends(node, c in FLOW)
                        if ends:
                            rows.append((len(ends), max(ends), f"{tax}:{tag}"))
            rows.sort(reverse=True)
            print(f"\n{t} / {c}")
            for n, last, name in rows[:6]:
                print(f"   {n:>2} annual period-ends, latest {last}  {name}")
            if not rows:
                print("   no candidate tags found")


if __name__ == "__main__":
    main()
