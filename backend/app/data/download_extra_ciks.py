# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Download company facts for extra registrants of a ticker (e.g. a predecessor of a new holding company).

Run from repo root (SEC_USER_AGENT must be set):  python -m backend.app.data.download_extra_ciks
Saves data/raw/edgar/companyfacts/<TICKER>__CIK<10 digits>.json; the original raw file is not touched.
Research / paper trading only. Not financial advice.
"""
import collections
import json
import time
from datetime import datetime, timezone

from backend.app.data.download_edgar import EDGAR, FACTS_DIR, FACTS_URL, fetch

EXTRA = {"XOM": [(34088, "EXXON")]}   # ticker -> [(CIK, text the registrant name must contain)]


def main():
    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    for t, items in EXTRA.items():
        for cik, must in items:
            path = FACTS_DIR / f"{t}__CIK{cik:010d}.json"
            if path.exists():
                print(f"{path.name} already downloaded")
                continue
            url = FACTS_URL.format(cik=cik)
            raw = fetch(url)
            if raw is None:
                print(f"{t}: download failed for CIK {cik}")
                continue
            obj = json.loads(raw)
            name = obj.get("entityName", "")
            forms, ends = collections.Counter(), []
            for tags in obj.get("facts", {}).values():
                for node in tags.values():
                    for items_ in node.get("units", {}).values():
                        for it in items_:
                            forms[it.get("form")] += 1
                            ends.append(it["end"])
            print(f"{t}: CIK {cik} registrant name = {name!r}")
            print(f"   forms: {forms.most_common(6)}")
            print(f"   period ends: {min(ends)} -> {max(ends)}")
            if must.upper() not in name.upper():
                print("   name is not what we expected, NOT saved. Paste these lines to me.")
                continue
            path.write_bytes(raw)
            with open(EDGAR / "manifest.jsonl", "a", encoding="utf-8") as man:
                man.write(json.dumps({"ticker": t, "cik": cik, "url": url, "bytes": len(raw),
                                      "downloaded_at": datetime.now(timezone.utc).isoformat()}) + "\n")
            print(f"   saved {path.name} ({len(raw) / 1e6:.1f} MB)")
            time.sleep(0.35)


if __name__ == "__main__":
    main()
