"""Tests for v1.1.0 scientific models, rotated 2D Gaussian, fit_global, and confidence bands."""

from __future__ import annotations

import numpy as np
import pytest

import batchfit
from batchfit.models import get_model
from batchfit.solver import _numerical_jacobian
from batchfit.surface import get_surface_model

V11_MODELS = [
    ("hill", np.linspace(0.05, 12.0, 80), [8.5, 2.2, 2.4, 0.5]),
    ("arrhenius", np.linspace(250.0, 600.0, 70), [1e4, 2200.0, 0.2]),
    ("stretched_exp", np.linspace(0.05, 6.0, 90), [4.0, 1.6, 0.72, 0.2]),
    ("weibull", np.linspace(0.05, 8.0, 90), [5.0, 2.5, 1.8, 0.3]),
    ("skew_gaussian", np.linspace(-5.0, 6.0, 120), [4.2, 0.4, 0.7, 1.4, 0.25]),
    ("fourier2", np.linspace(0.0, 2 * np.pi, 120), [0.5, 1.8, -0.9, 0.6, 0.4, 1.5]),
]


@pytest.mark.parametrize("model_name,x,true_params", V11_MODELS)
def test_v11_analytical_jacobian_and_recovery(model_name, x, true_params):
    mdl = get_model(model_name)
    p = np.asarray([true_params], dtype=np.float64)
    x_2d = x[None, :]

    j_ana = mdl.jacobian(x_2d, p)
    assert j_ana is not None
    j_num = _numerical_jacobian(mdl.eval, x_2d, p, eps=1e-6)
    np.testing.assert_allclose(j_ana, j_num, rtol=1e-3, atol=1e-4)

    y = mdl.eval(x_2d, p)[0]
    p0 = p[0] * 1.1 if model_name in ("arrhenius", "fourier2") else None
    res = batchfit.fit(model_name, x, y, p0=p0)
    assert res.converged
    assert res.r2 > 0.9999


def test_rotated_gaussian_2d_jacobian_and_fit():
    gx, gy = np.meshgrid(np.linspace(-4.0, 4.0, 25), np.linspace(-4.0, 4.0, 25))
    mdl = get_surface_model("gaussian2d_rot")
    true_p = np.array([[5.0, 0.4, -0.5, 1.4, 0.7, 0.55, 0.2]])
    xf, yf = gx.ravel()[None, :], gy.ravel()[None, :]

    j_ana = mdl.jacobian(xf, yf, true_p)
    assert j_ana is not None
    j_num = _numerical_jacobian(lambda _x, prm: mdl.eval(xf, yf, prm), xf, true_p, eps=1e-6)
    np.testing.assert_allclose(j_ana, j_num, rtol=1e-4, atol=1e-5)

    gz = mdl.eval(xf, yf, true_p).reshape(gx.shape)
    res = batchfit.fit_surface("gaussian2d_rot", gx, gy, gz)
    assert res.converged
    assert res.r2 > 0.99999


def test_fit_global_shared_parameters():
    rng = np.random.default_rng(11)
    x = np.linspace(-5.0, 5.0, 80)
    # 5 spectra sharing mu=0.6 and sigma=0.95, with different amplitudes & offsets
    amps = np.array([2.0, 3.5, 5.0, 4.2, 2.8])
    offs = np.array([0.1, 0.3, 0.2, 0.5, 0.15])
    y = amps[:, None] * np.exp(-0.5 * ((x[None, :] - 0.6) / 0.95) ** 2) + offs[:, None]
    y += rng.normal(0, 0.03, size=y.shape)

    gres = batchfit.fit_global("gaussian", x, y, shared_params=["mu", "sigma"])
    assert gres.converged
    assert gres.global_r2 > 0.998
    assert gres.shared["mu"] == pytest.approx(0.6, abs=0.02)
    assert gres.shared["sigma"] == pytest.approx(0.95, abs=0.02)
    np.testing.assert_allclose(gres.params[:, 0], amps, atol=0.1)
    assert "Shared Parameters" in gres.summary()


def test_confidence_band_1d_and_batch():
    rng = np.random.default_rng(5)
    x = np.linspace(-4.0, 4.0, 80)
    y = 3.0 * np.exp(-0.5 * ((x - 0.2) / 1.0) ** 2) + 0.3 + rng.normal(0, 0.1, size=x.shape)
    res = batchfit.fit("gaussian", x, y)

    y_pred, lo, hi = res.confidence_band(x)
    assert y_pred.shape == x.shape
    assert np.all(hi >= y_pred)
    assert np.all(y_pred >= lo)
    assert np.mean(hi - lo) > 0.0
