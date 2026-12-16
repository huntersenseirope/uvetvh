# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""HMM tests: filtered probabilities must be causal; smoothed ones would leak."""
import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM

from backend.app.ml.regime_hmm import filtered_probs

CUT = 305   # just after a regime switch at 300, where smoothing and filtering disagree most


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    sig = np.repeat([0.5, 2.0, 0.5, 2.0], 150)
    X = rng.normal(0, 1, (600, 2)) * sig[:, None]
    m = GaussianHMM(n_components=2, covariance_type="full", n_iter=200, random_state=0).fit(X)
    return m, X


def test_filtered_probs_do_not_use_future_data(toy):
    m, X = toy
    np.testing.assert_allclose(filtered_probs(m, X)[:CUT], filtered_probs(m, X[:CUT]), atol=1e-10)


def test_smoothed_probs_would_leak(toy):
    m, X = toy       # proves the test above could catch cheating
    assert not np.allclose(m.predict_proba(X)[:CUT], m.predict_proba(X[:CUT]), atol=1e-6)


def test_forward_algorithm_is_correct(toy):
    m, X = toy       # on the final day, smoothed and filtered probabilities must coincide
    np.testing.assert_allclose(filtered_probs(m, X)[-1], m.predict_proba(X)[-1], atol=1e-6)
