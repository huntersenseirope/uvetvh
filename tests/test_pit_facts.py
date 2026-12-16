# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Tests: point-in-time lookups must never use information that was not yet public."""
import numpy as np
import pandas as pd
import pytest

from backend.app.data.pit_facts import COLUMNS, asof, facts_from_json


@pytest.fixture
def facts():
    rows = [
        ("T", "revenue", "Revenues", 0, "2019-01-01", "2019-12-31", 100.0, "2020-02-01", "10-K", 2019, "FY", "a1"),
        ("T", "revenue", "Revenues", 0, "2019-01-01", "2019-12-31", 110.0, "2020-08-01", "10-K/A", 2019, "FY", "a2"),
        ("T", "revenue", "Revenues", 0, "2020-01-01", "2020-12-31", 120.0, "2021-02-01", "10-K", 2020, "FY", "a3"),
        ("T", "revenue", "SalesRevenueNet", 1, "2020-01-01", "2020-12-31", 999.0, "2021-02-01", "10-K", 2020, "FY", "a3"),
    ]
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c])
    df["period"] = "FY"
    return df


def val(facts, date):
    r = asof(facts, "T", "revenue", date)
    return None if r is None else r["val"]


def test_asof_respects_filing_dates_and_restatements(facts):
    assert val(facts, "2020-01-31") is None      # FY2019 not filed yet
    assert val(facts, "2020-02-01") is None      # filed that day: usable only from the NEXT day (D-028)
    assert val(facts, "2020-02-02") == 100.0
    assert val(facts, "2020-03-01") == 100.0     # restatement (110) not public yet
    assert val(facts, "2020-09-01") == 110.0     # now public
    assert val(facts, "2021-02-01") == 110.0     # FY2020 filed that very day: not yet usable
    assert val(facts, "2021-02-02") == 120.0     # and the preferred tag beats the 999 duplicate


def test_asof_never_returns_a_future_filing(facts):
    for d in pd.date_range("2019-06-01", "2022-06-01", periods=200):
        r = asof(facts, "T", "revenue", d)
        assert r is None or r["filed"] < d


def test_facts_from_json_parses_and_classifies():
    obj = {"facts": {"us-gaap": {
        "Assets": {"units": {"USD": [
            {"end": "2020-12-31", "val": 5.0, "accn": "x", "fy": 2020, "fp": "FY", "form": "10-K", "filed": "2021-02-01"},
            {"end": "2020-12-31", "val": 6.0, "accn": "y", "fy": 2020, "fp": "FY", "form": "8-K", "filed": "2021-02-02"}]}},
        "NetIncomeLoss": {"units": {"USD": [
            {"start": "2020-01-01", "end": "2020-03-31", "val": 1.0, "accn": "z", "fy": 2020, "fp": "Q1", "form": "10-Q", "filed": "2020-05-01"},
            {"start": "2020-01-01", "end": "2020-12-31", "val": 4.0, "accn": "x", "fy": 2020, "fp": "FY", "form": "10-K", "filed": "2021-02-01"}]}},
    }}}
    df = facts_from_json("T", obj)
    assert len(df) == 3                                            # the 8-K fact is excluded
    assert set(df.loc[df["concept"] == "assets", "period"]) == {"instant"}
    assert set(df.loc[df["concept"] == "net_income", "period"]) == {"Q", "FY"}


def _obj(tags):
    units = {t: {"units": {"USD": [{"start": "2020-01-01", "end": "2020-12-31", "val": v, "accn": "x",
                                    "fy": 2020, "fp": "FY", "form": "10-K", "filed": "2021-02-01"}]}}
             for t, v in tags.items()}
    return {"facts": {"us-gaap": units}}


def test_fallback_tags_map_to_the_concept():
    df = facts_from_json("T", _obj({
        "RevenuesNetOfInterestExpense": 1.0, "ProfitLoss": 2.0,
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": 3.0}))
    assert set(df["concept"]) == {"revenue", "net_income", "equity"}


def test_preferred_tag_wins_over_fallback_for_same_period():
    df = facts_from_json("T", _obj({"NetIncomeLoss": 10.0, "ProfitLoss": 12.0}))
    assert asof(df, "T", "net_income", "2021-03-01")["val"] == 10.0


from backend.app.data.pit_facts import one_definition_per_company


def _frame(rows):
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c])
    df["period"] = "instant"
    return df


def _rows(tag, prio, concept, years):
    return [("T", concept, tag, prio, None, f"{y}-12-31", 1.0, f"{y + 1}-02-15", "10-K", y, "FY", "a")
            for y in years]


def test_single_definition_keeps_the_best_covered_tag():
    df = _frame(_rows("Parent", 0, "equity", range(2016, 2019)) + _rows("Total", 1, "equity", range(2016, 2026)))
    out, chosen = one_definition_per_company(df)
    assert chosen[("T", "equity")] == "Total"
    assert set(out["tag"]) == {"Total"}


def test_single_definition_tie_goes_to_priority_and_revenue_passes_through():
    df = _frame(_rows("Parent", 0, "equity", range(2016, 2026)) + _rows("Total", 1, "equity", range(2016, 2026))
                + _rows("Revenues", 0, "revenue", range(2016, 2019))
                + _rows("RevenuesNetOfInterestExpense", 4, "revenue", range(2019, 2026)))
    out, chosen = one_definition_per_company(df)
    assert chosen[("T", "equity")] == "Parent"
    assert set(out.loc[out["concept"] == "revenue", "tag"]) == {"Revenues", "RevenuesNetOfInterestExpense"}
