"""Unit tests for the core vectorized batched Levenberg-Marquardt solver."""

from __future__ import annotations

import numpy as np
import pytest

import batchfit
from batchfit.solver import batched_lm


def _exp_func(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p[:, 0:1] * np.exp(p[:, 1:2] * x) + p[:, 2:3]


def _exp_jac(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    e = np.exp(p[:, 1:2] * x)
    return np.stack([e, p[:, 0:1] * x * e, np.ones_like(e)], axis=-1)


def test_batched_lm_exact_recovery_analytical_and_numerical():
    rng = np.random.default_rng(123)
    b, n = 64, 80
    x = np.linspace(0.0, 4.0, n)
    true_p = np.column_stack(
        [
            rng.uniform(1.5, 5.0, size=b),
            rng.uniform(-1.5, -0.3, size=b),
            rng.uniform(-1.0, 2.0, size=b),
        ]
    )
    y = _exp_func(x[None, :], true_p)
    p0 = true_p + rng.normal(0, 0.25, size=true_p.shape)

    res_ana = batched_lm(_exp_func, x, y, p0, jac=_exp_jac)
    res_num = batched_lm(_exp_func, x, y, p0, jac=None)

    assert np.all(res_ana.converged)
    assert np.all(res_num.converged)
    np.testing.assert_allclose(res_ana.params, true_p, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_num.params, true_p, rtol=1e-4, atol=1e-4)
    assert np.all(res_ana.r2 > 0.999999)
    assert np.all(res_ana.rmse < 1e-6)


def test_batched_lm_box_bounds():
    x = np.linspace(0.0, 5.0, 60)
    true_p = np.array([[3.0, -0.8, 0.5], [4.0, -1.2, 1.0]])
    y = _exp_func(x[None, :], true_p)
    # Constrain 'a' <= 2.5 and 'c' >= 0.8
    lower = np.array([0.0, -5.0, 0.8])
    upper = np.array([2.5, 0.0, 5.0])
    p0 = np.array([1.0, -0.5, 1.0])

    res = batched_lm(_exp_func, x, y, p0, jac=_exp_jac, bounds=(lower, upper))
    assert np.all(res.params >= lower - 1e-12)
    assert np.all(res.params <= upper + 1e-12)
    # Curve 0 should hit upper bound on 'a' and lower bound on 'c'
    assert res.params[0, 0] == pytest.approx(2.5, abs=1e-4)
    assert res.params[0, 2] == pytest.approx(0.8, abs=1e-4)


def test_batched_lm_weighted_fit():
    x = np.linspace(0.0, 10.0, 50)
    y_clean = 2.0 * x + 1.0
    y = y_clean.copy()
    # Inject one huge outlier at index 25 with large sigma
    y[25] += 50.0
    sigma = np.ones_like(x)
    sigma[25] = 1e4

    res_weighted = batchfit.fit("linear", x, y, sigma=sigma)
    res_unweighted = batchfit.fit("linear", x, y)

    assert abs(res_weighted.params[0] - 2.0) < 1e-3
    assert abs(res_weighted.params[1] - 1.0) < 1e-2
    assert abs(res_unweighted.params[1] - 1.0) > 0.2


def test_batched_lm_per_curve_2d_x():
    b, n = 10, 40
    x = np.linspace(0.0, 2.0, n)[None, :] + np.arange(b)[:, None] * 0.2
    true_a = np.linspace(1.0, 3.0, b)
    true_b = np.linspace(-2.0, 2.0, b)
    y = true_a[:, None] * x + true_b[:, None]

    res = batchfit.fit("linear", x, y)
    np.testing.assert_allclose(res.params[:, 0], true_a, atol=1e-6)
    np.testing.assert_allclose(res.params[:, 1], true_b, atol=1e-6)


def test_batched_lm_handles_nan_and_constant_curves_without_crashing():
    x = np.linspace(-3.0, 3.0, 60)
    y_good = 3.0 * np.exp(-0.5 * ((x - 0.5) / 0.8) ** 2) + 0.2
    y_nan = y_good.copy()
    y_nan[10] = np.nan
    y_flat = np.full_like(x, 1.0)
    y_batch = np.vstack([y_good, y_nan, y_flat])

    res = batchfit.fit("gaussian", x, y_batch)
    assert res.params.shape == (3, 4)
    assert np.all(np.isfinite(res.params))
    # Good and single-NaN curves should still recover accurate parameters
    np.testing.assert_allclose(res.params[0], [3.0, 0.5, 0.8, 0.2], atol=1e-4)
    np.testing.assert_allclose(res.params[1], [3.0, 0.5, 0.8, 0.2], atol=1e-4)
