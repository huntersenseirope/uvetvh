# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Tests for point-in-time fundamental features."""
import numpy as np
import pandas as pd
import pytest

from backend.app.data.fund_features import FUND_COLS, annual_snapshots, pit_join
from backend.app.data.pit_facts import COLUMNS


def _facts():
    f = "2021-02-15"
    rows = [
        ("T", "revenue", "Revenues", 0, None, "2020-12-31", 200.0, f, "10-K", 2020, "FY", "A1", "FY"),
        ("T", "revenue", "Revenues", 0, None, "2019-12-31", 160.0, f, "10-K", 2020, "FY", "A1", "FY"),
        ("T", "net_income", "NetIncomeLoss", 0, None, "2020-12-31", 20.0, f, "10-K", 2020, "FY", "A1", "FY"),
        ("T", "assets", "Assets", 0, None, "2020-12-31", 400.0, f, "10-K", 2020, "FY", "A1", "instant"),
        ("T", "equity", "StockholdersEquity", 0, None, "2020-12-31", 100.0, f, "10-K", 2020, "FY", "A1", "instant"),
    ]
    df = pd.DataFrame(rows, columns=COLUMNS + ["period"])
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c])
    return df


def test_snapshot_ratios_are_built_inside_one_filing():
    s = annual_snapshots(_facts())
    assert len(s) == 1
    r = s.iloc[0]
    assert r["end"] == pd.Timestamp("2020-12-31")
    assert r["net_margin"] == pytest.approx(0.1)
    assert r["roe"] == pytest.approx(0.2)
    assert r["roa"] == pytest.approx(0.05)
    assert r["leverage"] == pytest.approx(4.0)
    assert r["rev_growth"] == pytest.approx(0.25)


def test_pit_join_waits_for_filing_and_ignores_old_amendments():
    def snap(end, filed, m):
        d = {"ticker": "T", "end": pd.Timestamp(end), "filed": pd.Timestamp(filed)}
        d.update({c: np.nan for c in FUND_COLS})
        d["net_margin"] = m
        return d

    snaps = pd.DataFrame([snap("2019-12-31", "2020-02-15", 0.1),
                          snap("2020-12-31", "2021-02-15", 0.2),
                          snap("2019-12-31", "2021-06-01", 0.5)])     # late amendment of an OLDER year
    days = pd.to_datetime(["2020-02-15", "2020-02-16", "2021-02-15", "2021-02-16", "2021-07-01"])
    out = pit_join(pd.DataFrame({"date": days, "ticker": "T"}), snaps).set_index("date")["net_margin"]
    assert pd.isna(out.loc["2020-02-15"])                 # filed that very day: not usable yet
    assert out.loc["2020-02-16"] == pytest.approx(0.1)
    assert out.loc["2021-02-15"] == pytest.approx(0.1)    # new filing not usable on its own filing day
    assert out.loc["2021-02-16"] == pytest.approx(0.2)
    assert out.loc["2021-07-01"] == pytest.approx(0.2)    # the old-year amendment is ignored
