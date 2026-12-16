"""Download SEC EDGAR 'company facts' (XBRL financial data) for the universe. Raw JSON is saved untouched.

Run from repo root:
    $env:SEC_USER_AGENT = "Your Name your.email@example.com"
    python -m backend.app.data.download_edgar             (skips files you already have)
    python -m backend.app.data.download_edgar --refresh   (re-download everything)
SEC rules: identify yourself in the User-Agent and stay under 10 requests/second (we do ~3).
Research / paper trading only. Not financial advice.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
EDGAR = ROOT / "data" / "raw" / "edgar"
FACTS_DIR = EDGAR / "companyfacts"
TICKER_MAP = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


def user_agent():
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in ua:
        raise SystemExit('Set your contact first (the SEC requires it), for example:\n'
                         '  $env:SEC_USER_AGENT = "Your Name your.email@example.com"')
    return ua


def fetch(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent()})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            print(f"   HTTP {e.code} for {url} (try {i + 1}/{tries})")
            if e.code == 404:
                return None
            if e.code in (403, 429):
                print("   403/429 usually means an unclear User-Agent or too many requests.")
        except Exception as e:
            print(f"   {type(e).__name__}: {str(e)[:80]} (try {i + 1}/{tries})")
        time.sleep(2 ** i)
    return None


def norm(t):
    return t.upper().replace(".", "-")


def main():
    refresh = "--refresh" in sys.argv
    cfg = yaml.safe_load(open(ROOT / "configs" / "universe.yaml"))
    tickers = [t for g in cfg["tickers"].values() for t in g]
    FACTS_DIR.mkdir(parents=True, exist_ok=True)

    map_file = EDGAR / "company_tickers.json"
    if refresh or not map_file.exists():
        raw = fetch(TICKER_MAP)
        if raw is None:
            raise SystemExit("Could not download the ticker -> CIK map. See the messages above.")
        map_file.write_bytes(raw)
    entries = json.loads(map_file.read_text(encoding="utf-8")).values()
    mapping = {norm(v["ticker"]): int(v["cik_str"]) for v in entries}

    done, skipped, failed, total = 0, 0, [], 0
    with open(EDGAR / "manifest.jsonl", "a", encoding="utf-8") as man:
        for t in tickers:
            path = FACTS_DIR / f"{t}.json"
            if path.exists() and not refresh:
                skipped += 1
                continue
            cik = mapping.get(norm(t))
            if cik is None:
                print(f"{t}: not found in the SEC ticker map")
                failed.append(t)
                continue
            url = FACTS_URL.format(cik=cik)
            raw = fetch(url)
            if raw is None:
                failed.append(t)
                continue
            json.loads(raw)                      # validation only; bytes on disk stay untouched
            path.write_bytes(raw)
            man.write(json.dumps({"ticker": t, "cik": cik, "url": url, "bytes": len(raw),
                                  "downloaded_at": datetime.now(timezone.utc).isoformat()}) + "\n")
            done += 1
            total += len(raw)
            print(f"{t:<6} CIK {cik:>8}  {len(raw) / 1e6:5.1f} MB")
            time.sleep(0.35)

    print(f"\nDownloaded {done}, already had {skipped}, failed {len(failed)} {failed}")
    print(f"New data this run: {total / 1e6:.0f} MB (folder is gitignored)")


if __name__ == "__main__":
    main()
