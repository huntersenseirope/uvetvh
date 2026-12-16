# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""Compare two XBRL tags year by year for one company (read-only).

Run from repo root:  python -m backend.app.data.inspect_tags TICKER TAG_A TAG_B flow|stock
Research / paper trading only. Not financial advice.
"""
import sys

from backend.app.data.diagnose_gaps import annual_values, load


def main():
    t, a, b, kind = sys.argv[1:5]
    us = load(t).get("facts", {}).get("us-gaap", {})
    va = annual_values(us.get(a, {}), kind == "flow")
    vb = annual_values(us.get(b, {}), kind == "flow")
    fmt = lambda v: "-" if v is None else f"{v / 1e9:,.3f}B"
    print(f"{t}: A = {a}\n{' ' * len(t)}  B = {b}")
    for e in sorted(set(va) | set(vb)):
        print(f"  {e}   A {fmt(va.get(e)):>14}   B {fmt(vb.get(e)):>14}")


if __name__ == "__main__":
    main()
