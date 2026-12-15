"""Tests for Voigt, MultiPeak, DampedSine, MichaelisMenten, and 2D surface fitting."""

from __future__ import annotations

import numpy as np
import pytest

import batchfit
from batchfit.models import MultiPeak, get_model
from batchfit.solver import _numerical_jacobian
from batchfit.surface import get_surface_model, list_surface_models

NEW_1D_MODELS = [
    ("voigt", np.linspace(-6, 6, 120), [4.0, 0.5, 0.9, 0.6, 0.25]),
    ("damped_sine", np.linspace(0, 8, 120), [3.0, 0.35, 2.2, 0.5, -0.2]),
    ("michaelis_menten", np.linspace(0.1, 10, 80), [12.0, 1.8]),
    ("gaussian2", np.linspace(-6, 6, 140), [4.0, -1.8, 0.8, 2.8, 1.6, 0.9, 0.3]),
    ("lorentzian2", np.linspace(-6, 6, 140), [3.5, -1.6, 0.7, 2.5, 1.8, 0.8, 0.2]),
    ("voigt2", np.linspace(-6, 6, 140), [4.0, -2.0, 0.7, 0.4, 3.0, 1.8, 0.8, 0.7, 0.2]),
]


@pytest.mark.parametrize("model_name,x,true_params", NEW_1D_MODELS)
def test_new_1d_analytical_jacobian_matches_finite_diff(model_name, x, true_params):
    mdl = get_model(model_name)
    p = np.asarray([true_params], dtype=np.float64)
    x_2d = x[None, :]
    j_ana = mdl.jacobian(x_2d, p)
    assert j_ana is not None
    j_num = _numerical_jacobian(mdl.eval, x_2d, p, eps=1e-6)
    np.testing.assert_allclose(j_ana, j_num, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("model_name,x,true_params", NEW_1D_MODELS)
def test_new_1d_models_recovery_with_auto_guess(model_name, x, true_params):
    mdl = get_model(model_name)
    p_true = np.asarray(true_params, dtype=np.float64)
    y = mdl.eval(x[None, :], p_true[None, :])[0]

    # Auto-guess should converge cleanly on all of these
    res = batchfit.fit(model_name, x, y)
    assert res.converged
    assert res.r2 > 0.9999

    # Batch recovery (8 curves)
    y_batch = np.tile(y, (8, 1))
    res_b = batchfit.fit(model_name, x, y_batch)
    assert res_b.is_batch
    assert np.all(res_b.r2 > 0.9999)


def test_multipeak_dynamic_shortcut_and_class():
    mdl = get_model("gaussian3")
    assert isinstance(mdl, MultiPeak)
    assert mdl.n_peaks == 3
    assert mdl.n_params == 10  # 3 * 3 + 1

    mdl4 = get_model("voigt4")
    assert isinstance(mdl4, MultiPeak)
    assert mdl4.n_peaks == 4
    assert mdl4.n_params == 17  # 4 * 4 + 1


SURFACE_TEST_CASES = [
    ("plane2d", [1.5, -0.8, 2.2]),
    ("poly2d", [1.0, 0.5, -0.4, 0.3, -0.2, 0.25]),
    ("gaussian2d", [5.0, 0.6, -0.7, 1.1, 1.3, 0.3]),
]


@pytest.mark.parametrize("model_name,true_params", SURFACE_TEST_CASES)
def test_surface_analytical_jacobian_and_single_fit(model_name, true_params):
    gx, gy = np.meshgrid(np.linspace(-4, 4, 25), np.linspace(-4, 4, 25))
    mdl = get_surface_model(model_name)
    p = np.asarray([true_params], dtype=np.float64)
    xf, yf = gx.ravel()[None, :], gy.ravel()[None, :]

    j_ana = mdl.jacobian(xf, yf, p)
    assert j_ana is not None
    j_num = _numerical_jacobian(lambda _x, prm: mdl.eval(xf, yf, prm), xf, p, eps=1e-6)
    np.testing.assert_allclose(j_ana, j_num, rtol=1e-4, atol=1e-5)

    gz = mdl.eval(xf, yf, p).reshape(gx.shape)
    res = batchfit.fit_surface(model_name, gx, gy, gz)
    assert not res.is_batch
    assert res.converged
    assert res.r2 > 0.99999
    assert res.z_hat.shape == gx.shape
    assert res.predict(gx, gy).shape == gx.shape
    np.testing.assert_allclose(res.params, true_params, rtol=1e-4, atol=1e-4)
    assert model_name in res.summary()


def test_batched_2d_gaussian_psf_images():
    rng = np.random.default_rng(99)
    b = 40
    gx, gy = np.meshgrid(np.linspace(-4, 4, 21), np.linspace(-4, 4, 21))
    true_p = np.column_stack(
        [
            rng.uniform(2.0, 6.0, size=b),
            rng.uniform(-1.2, 1.2, size=b),
            rng.uniform(-1.2, 1.2, size=b),
            rng.uniform(0.6, 1.4, size=b),
            rng.uniform(0.6, 1.4, size=b),
            rng.uniform(0.1, 0.5, size=b),
        ]
    )
    mdl = get_surface_model("gaussian2d")
    z_batch = mdl.eval(gx.ravel()[None, :], gy.ravel()[None, :], true_p).reshape((b, *gx.shape))

    res = batchfit.fit_surface("gaussian2d", gx, gy, z_batch)
    assert res.is_batch
    assert res.batch_size == b
    assert res.z_hat.shape == (b, 21, 21)
    assert np.all(res.converged)
    assert np.all(res.r2 > 0.99999)
    np.testing.assert_allclose(res.params, true_p, rtol=1e-4, atol=1e-4)


def test_custom_surface_expression():
    gx, gy = np.meshgrid(np.linspace(-3, 3, 20), np.linspace(-3, 3, 20))
    gz = 2.0 * gx**2 - 1.5 * gy**2 + 0.5 * gx * gy + 3.0
    res = batchfit.fit_surface("a * x^2 + b * y^2 + c * x * y + d", gx, gy, gz, p0=[1.0, -1.0, 0.0, 1.0])
    assert res.converged
    np.testing.assert_allclose(res.params, [2.0, -1.5, 0.5, 3.0], atol=1e-4)
    assert "gaussian2d" in list_surface_models()


@pytest.mark.parametrize("loss_name", ["huber", "soft_l1", "cauchy"])
def test_robust_loss_ignores_cosmic_ray_outliers(loss_name):
    x = np.linspace(-5.0, 5.0, 100)
    true_p = np.array([3.5, 0.5, 1.0, 0.2])
    y = true_p[0] * np.exp(-0.5 * ((x - true_p[1]) / true_p[2]) ** 2) + true_p[3]
    y_spiked = y.copy()
    y_spiked[[15, 50, 82]] += 8.0  # huge outliers

    res_ls = batchfit.fit("gaussian", x, y_spiked, loss="linear")
    res_rob = batchfit.fit("gaussian", x, y_spiked, loss=loss_name, f_scale=0.25)

    err_ls = np.linalg.norm(res_ls.params - true_p)
    err_rob = np.linalg.norm(res_rob.params - true_p)
    assert err_rob < err_ls
    assert err_rob < 0.25


def test_multi_start_improves_bad_initial_guess():
    x = np.linspace(0.0, 6.0, 100)
    y = 3.0 * np.exp(-0.4 * x) * np.sin(2.5 * x + 0.3) + 0.1
    # Deliberately poor p0 with wrong frequency
    res_multi = batchfit.fit("damped_sine", x, y, p0=[2.0, 0.2, 1.8, 0.0, 0.0], n_starts=12, start_scale=0.4)
    assert res_multi.r2 > 0.999


def test_compare_selects_true_model_by_bic():
    rng = np.random.default_rng(1)
    x = np.linspace(-5.0, 5.0, 120)
    y = 4.0 * np.exp(-0.5 * ((x - 0.3) / 1.0) ** 2) + 0.2 + rng.normal(0, 0.04, size=x.shape)

    cmp = batchfit.compare(x, y, models=["linear", "poly3", "exponential", "gaussian", "lorentzian"], criterion="bic")
    assert cmp.best.model.name == "gaussian"
    assert "Best model: gaussian" in cmp.summary()

