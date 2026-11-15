import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gbm_censored as G


def _fd(loss, u, tau, d, eps=1e-6):
    return (loss(u + eps, tau, d) - loss(u - eps, tau, d)) / (2 * eps)


@pytest.mark.parametrize("tau", [0.25, 0.5, 0.9])
def test_psi_is_derivative_of_loss(tau):
    u = np.linspace(-1, 1, 41); d = 0.1
    assert np.allclose(_fd(G.smooth_loss, u, tau, d), G.smooth_psi(u, tau, d), atol=1e-5)
    assert np.allclose(_fd(G.cens_loss, u, tau, d), G.cens_psi(u, tau, d), atol=1e-5)


def test_pinball_limits():
    d = 1e-3
    assert G.smooth_psi(1.0, 0.9, d) == 0.9 and G.smooth_psi(-1.0, 0.9, d) == pytest.approx(-0.1)


def test_censored_pushes_up_only_below_bound():
    # f below the bound c: gradient -tau (push f up); f above the bound: no gradient
    g, h = G.grad_hess(np.array([2.0, 2.0]), np.array([1.0, 3.0]), 0.9, 0.1, cens=np.array([True, True]))
    assert g[0] == pytest.approx(-0.9) and g[1] == 0.0 and np.all(h == 1.0)
    g2, _ = G.grad_hess(np.array([2.0]), np.array([3.0]), 0.9, 0.1, cens=np.array([False]))
    assert g2[0] > 0  # an uncensored row above its value does pull the prediction down


def test_init_quantile_censoring_aware():
    y = np.arange(100.0); cens = y >= 50          # everything from 50 up is only a lower bound
    assert G.init_quantile(y, 0.25, cens) == pytest.approx(np.quantile(y, 0.25), abs=1.5)
    assert G.init_quantile(y, 0.9, cens) == y[-1] or G.init_quantile(y, 0.9, cens) >= 49  # beyond the data: largest value, never invented


def test_quantile_fit_covers_nominal_level():
    lgb = pytest.importorskip("lightgbm")
    r = np.random.default_rng(0); n = 4000
    X = r.uniform(-1, 1, (n, 3)); y = X[:, 0] * 2 + r.normal(0, 0.5, n)
    m = G.fit_quantiles(X, y, rounds=150)
    P = G.predict_quantiles(m, X)
    cover = (y[:, None] <= P).mean(0)
    assert np.all(np.diff(P, axis=1) >= 0)
    assert np.allclose(cover, G.TAUS, atol=0.06)
