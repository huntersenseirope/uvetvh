# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Lookahead tests: features must not change when future data is removed."""
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from backend.app.data.build_features import compute_features, load_wide

CUT = 1500  # index of the cut-off date


@pytest.fixture(scope="module")
def data():
    return load_wide()


def test_features_do_not_use_future_data(data):
    px, volume = data
    cut_date = px.index[CUT]
    full = compute_features(px, volume)
    part = compute_features(px.loc[:cut_date], volume.loc[:cut_date])
    for name in full:
        assert_frame_equal(full[name].loc[:cut_date], part[name],
                           check_exact=False, rtol=1e-9, atol=1e-12)


def test_detector_catches_a_leaky_feature(data):
    px, _ = data
    cut_date = px.index[CUT]

    def leaky(p):  # peeks 5 days into the future on purpose
        return np.log(p.shift(-5) / p)

    with pytest.raises(AssertionError):
        assert_frame_equal(leaky(px).loc[:cut_date], leaky(px.loc[:cut_date]),
                           check_exact=False)


from backend.app.data.build_features import clean_volume


def test_volume_glitch_is_cleaned(data):
    px, volume = data
    cleaned, bad = clean_volume(volume)
    assert bool(bad.loc["2021-03-16", "BRK-B"])
    assert cleaned.loc["2021-03-16", "BRK-B"] > 1_000_000
