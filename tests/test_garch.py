# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""Tests for the GARCH recursion and horizon forecast."""
import numpy as np
import pytest

from backend.app.ml.garch_vol import garch_next_var, horizon_vol
from backend.app.ml.vol_models import ANN

OM, AL, BE = 0.05, 0.08, 0.90
V = OM / (1 - AL - BE)   # long-run variance


def test_garch_recursion_is_causal():
    e = np.random.default_rng(0).normal(0, 1.5, 400)
    full = garch_next_var(e, OM, AL, BE, 2.0)
    part = garch_next_var(e[:250], OM, AL, BE, 2.0)
    np.testing.assert_allclose(full[:250], part, atol=1e-12)


def test_forecast_is_flat_at_long_run_variance():
    out = horizon_vol(np.array([V]), OM, AL, BE)
    assert out[0] == pytest.approx(np.sqrt(ANN * V / 1e4))


def test_forecast_mean_reverts_toward_long_run():
    out = horizon_vol(np.array([4 * V]), OM, AL, BE)[0]
    assert np.sqrt(ANN * V / 1e4) < out < np.sqrt(ANN * 4 * V / 1e4)
