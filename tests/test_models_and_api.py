"""Tests for built-in models, analytical Jacobians, custom expressions, API, and codegen."""

from __future__ import annotations

import numpy as np
import pytest

import batchfit
from batchfit.models import CustomModel, get_model, list_models
from batchfit.solver import _numerical_jacobian

MODEL_TEST_CASES = [
    ("linear", np.linspace(-2, 5, 50), [2.5, -1.3]),
    ("poly2", np.linspace(-3, 3, 60), [1.2, -0.5, 0.8]),
    ("poly3", np.linspace(-2, 2, 60), [0.5, 1.0, -0.7, 0.3]),
    ("exponential", np.linspace(0, 4, 80), [3.2, -0.9, 0.4]),
    ("double_exponential", np.linspace(0, 5, 100), [3.0, -0.5, 2.0, -2.5, 0.2]),
    ("power", np.linspace(0.5, 6, 70), [2.1, 0.65, 0.5]),
    ("gaussian", np.linspace(-5, 5, 100), [4.0, 0.7, 1.1, 0.3]),
    ("lorentzian", np.linspace(-5, 5, 100), [3.5, -0.4, 0.9, 0.2]),
    ("logistic", np.linspace(-6, 6, 90), [8.0, 1.3, 0.6, 1.5]),
    ("sine", np.linspace(0, 4 * np.pi, 120), [2.2, 1.5, 0.4, -0.3]),
]


@pytest.mark.parametrize("model_name,x,true_params", MODEL_TEST_CASES)
def test_analytical_jacobian_matches_finite_differences(model_name, x, true_params):
    mdl = get_model(model_name)
    p = np.asarray([true_params], dtype=np.float64)
    x_2d = x[None, :]
    j_ana = mdl.jacobian(x_2d, p)
    assert j_ana is not None
    j_num = _numerical_jacobian(mdl.eval, x_2d, p, eps=1e-6)
    np.testing.assert_allclose(j_ana, j_num, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("model_name,x,true_params", MODEL_TEST_CASES)
def test_builtin_models_single_and_batch_recovery(model_name, x, true_params):
    mdl = get_model(model_name)
    p_true = np.asarray(true_params, dtype=np.float64)
    y_1d = mdl.eval(x[None, :], p_true[None, :])[0]

    # Single-curve fit (with auto-guess for all except double_exp where close p0 helps uniqueness)
    p0 = p_true * 1.15 if model_name == "double_exponential" else None
    res1 = batchfit.fit(model_name, x, y_1d, p0=p0)
    assert not res1.is_batch
    assert res1.params.shape == (mdl.n_params,)
    assert res1.r2 > 0.9999
    assert res1.predict(x).shape == x.shape

    # Batch fit (5 curves)
    y_batch = np.tile(y_1d, (5, 1))
    res_b = batchfit.fit(model_name, x, y_batch, p0=p0)
    assert res_b.is_batch
    assert res_b.params.shape == (5, mdl.n_params)
    assert np.all(res_b.r2 > 0.9999)
    assert res_b.predict(x).shape == (5, x.shape[0])


def test_custom_expression_model_and_safety():
    x = np.linspace(0.0, 5.0, 80)
    y = 2.5 * np.exp(-0.6 * x) + 0.4 * x + 1.0

    res = batchfit.fit("a * exp(-b * x) + c * x + d", x, y, p0=[2.0, 0.5, 0.2, 0.5])
    assert res.converged
    np.testing.assert_allclose(res.params, [2.5, 0.6, 0.4, 1.0], atol=1e-4)

    # Unsafe expressions must be rejected by AST validator
    with pytest.raises(ValueError):
        CustomModel.from_expression("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        CustomModel.from_expression("open('secret.txt')")


def test_custom_callable_model():
    def my_decay(x, amp, rate, offset):
        return amp * np.exp(-rate * x) + offset

    x = np.linspace(0, 4, 60)
    y = my_decay(x, 3.0, 1.2, 0.5)
    res = batchfit.fit(my_decay, x, y, p0=[2.0, 1.0, 0.1])
    assert res.converged
    np.testing.assert_allclose(res.params, [3.0, 1.2, 0.5], atol=1e-5)


def test_summary_to_dict_and_codegen():
    x = np.linspace(-4, 4, 80)
    y = 2.0 * np.exp(-0.5 * ((x - 0.3) / 0.9) ** 2) + 0.1
    res = batchfit.fit("gaussian", x, y)

    summary = res.summary()
    assert "gaussian" in summary
    assert "R²" in summary

    d = res.to_dict()
    assert set(d["params"].keys()) == {"A", "mu", "sigma", "c"}

    code = res.to_code(data_source="spectra.csv")
    assert "import batchfit" in code
    assert "batchfit.fit(" in code
    # Ensure generated code is valid Python syntax
    compile(code, "<generated>", "exec")


def test_list_models():
    models = list_models()
    assert "gaussian" in models
    assert "exponential" in models
    assert "logistic" in models
