# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""Point-in-time fundamentals from SEC EDGAR company facts. Research only.

RULE (D-028): a fact is usable only on trading days STRICTLY AFTER its EDGAR `filed` date.
Restatements: at each date we use the latest value that was already public.
TAGS (D-029): chosen by accounting meaning only, in priority order; a lower-priority tag is a fallback.
"""
import numpy as np
import pandas as pd

CONCEPTS = {   # our name -> XBRL us-gaap tags, in priority order
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
}
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}
COLUMNS = ["ticker", "concept", "tag", "prio", "start", "end", "val", "filed", "form", "fy", "fp", "accn"]


def facts_from_json(ticker, obj):
    """One company's raw JSON -> tidy table of selected facts (never edits the raw file)."""
    usgaap = obj.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept, tags in CONCEPTS.items():
        for prio, tag in enumerate(tags):
            node = usgaap.get(tag)
            if not node:
                continue
            for unit, items in node.get("units", {}).items():
                if unit not in ("USD", "USD/shares"):
                    continue
                for it in items:
                    if it.get("form") in FORMS:
                        rows.append((ticker, concept, tag, prio, it.get("start"), it["end"], float(it["val"]),
                                     it["filed"], it["form"], it.get("fy"), it.get("fp"), it.get("accn")))
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c])
    days = (df["end"] - df["start"]).dt.days
    df["period"] = np.select([df["start"].isna(), days.between(80, 100), days.between(350, 380)],
                             ["instant", "Q", "FY"], default="other")
    return df


def asof(facts, ticker, concept, date, period="FY"):
    """Latest value of `concept` known BEFORE `date`: newest period end, then preferred tag,
    then newest filing (so restatements count only once public). Returns a row or None."""
    date = pd.Timestamp(date)
    f = facts[(facts["ticker"] == ticker) & (facts["concept"] == concept)
              & (facts["period"] == period) & (facts["filed"] < date)]
    if f.empty:
        return None
    return f.sort_values(["end", "prio", "filed"], ascending=[True, False, True]).iloc[-1]


SINGLE_DEFINITION = ["equity", "net_income"]   # tags differ in meaning; never mix them within a company (D-030)


def one_definition_per_company(facts, concepts=SINGLE_DEFINITION, since="2015-01-01"):
    """Keep ONE tag per (ticker, concept): most annual period-ends since `since`, ties -> best priority.
    Returns (filtered facts, {(ticker, concept): chosen tag}). Other concepts pass through unchanged."""
    out = [facts[~facts["concept"].isin(concepts)]]
    chosen = {}
    for (t, c), g in facts[facts["concept"].isin(concepts)].groupby(["ticker", "concept"]):
        ann = g[g["form"].str.startswith("10-K") & (g["end"] >= since) & g["period"].isin(["FY", "instant"])]
        prios = g.groupby("tag")["prio"].min()
        counts = ann.groupby("tag")["end"].nunique()
        if counts.empty:
            tag = prios.idxmin()
        else:
            rank = pd.DataFrame({"n": counts, "prio": prios.reindex(counts.index)})
            tag = rank.sort_values(["n", "prio"], ascending=[False, True]).index[0]
        chosen[(t, c)] = tag
        out.append(g[g["tag"] == tag])
    return pd.concat(out, ignore_index=True), chosen
