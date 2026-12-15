"""Built-in scientific curve-fitting models with analytical Jacobians and auto-guesses.

Every model is fully vectorized over batch dimension ``B``:
- ``x`` has shape ``(1, N)`` or ``(B, N)``
- ``params`` has shape ``(B, P)``
- ``eval(x, params)`` returns shape ``(B, N)``
- ``jacobian(x, params)`` returns shape ``(B, N, P)``
- ``guess(x, y)`` returns shape ``(B, P)``
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np


def _safe_exp(z: np.ndarray) -> np.ndarray:
    """Clipped exponential to prevent overflow during line search."""
    return np.exp(np.clip(z, -60.0, 60.0))


class Model(ABC):
    """Base class for vectorized curve-fitting models."""

    name: str
    formula: str
    param_names: tuple[str, ...]

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @abstractmethod
    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Evaluate model at ``x`` with parameters ``params`` -> shape ``(B, N)``."""

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray | None:
        """Return analytical Jacobian of shape ``(B, N, P)``, or ``None`` for finite-diff."""
        return None

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return vectorized initial parameter guess of shape ``(B, P)``."""
        return np.ones((y.shape[0], self.n_params), dtype=np.float64)

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Optional default box bounds ``(lower, upper)``."""
        return None


class Linear(Model):
    """Linear model: ``y = a * x + b``."""

    name = "linear"
    formula = "a * x + b"
    param_names = ("a", "b")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a = params[:, 0:1]
        b = params[:, 1:2]
        return a * x + b

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        b_size = params.shape[0]
        x_b = np.broadcast_to(x, (b_size, x.shape[1]))
        ones = np.ones_like(x_b)
        return np.stack([x_b, ones], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        x_mean = np.nanmean(x_b, axis=1, keepdims=True)
        y_mean = np.nanmean(y, axis=1, keepdims=True)
        dx = x_b - x_mean
        dy = y - y_mean
        denom = np.nansum(dx * dx, axis=1)
        a = np.where(denom > 1e-15, np.nansum(dx * dy, axis=1) / np.maximum(denom, 1e-15), 0.0)
        b = y_mean[:, 0] - a * x_mean[:, 0]
        return np.stack([a, b], axis=-1)


class Polynomial(Model):
    """Polynomial model: ``y = c0 + c1*x + c2*x^2 + ... + cd*x^d``."""

    def __init__(self, degree: int = 2) -> None:
        if degree < 0 or degree > 12:
            raise ValueError("Polynomial degree must be between 0 and 12.")
        self.degree = int(degree)
        self.name = f"poly{self.degree}"
        self.param_names = tuple(f"c{i}" for i in range(self.degree + 1))
        terms = []
        for i in range(self.degree + 1):
            if i == 0:
                terms.append("c0")
            elif i == 1:
                terms.append("c1 * x")
            else:
                terms.append(f"c{i} * x^{i}")
        self.formula = " + ".join(terms)

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        # Horner's method for numerical stability
        res = np.broadcast_to(params[:, self.degree : self.degree + 1], (params.shape[0], x.shape[1])).copy()
        for k in range(self.degree - 1, -1, -1):
            res = res * x + params[:, k : k + 1]
        return res

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        b_size = params.shape[0]
        n_pts = x.shape[1]
        x_b = np.broadcast_to(x, (b_size, n_pts))
        jac = np.empty((b_size, n_pts, self.degree + 1), dtype=np.float64)
        jac[:, :, 0] = 1.0
        for k in range(1, self.degree + 1):
            jac[:, :, k] = jac[:, :, k - 1] * x_b
        return jac

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Fast closed-form linear least-squares guess when x is shared
        b_size = y.shape[0]
        if x.shape[0] == 1 and np.all(np.isfinite(y)):
            vander = np.vander(x[0], N=self.degree + 1, increasing=True)  # (N, P)
            coeffs, *_ = np.linalg.lstsq(vander, y.T, rcond=None)  # (P, B)
            return coeffs.T.astype(np.float64)
        out = np.zeros((b_size, self.degree + 1), dtype=np.float64)
        out[:, 0] = np.nanmean(y, axis=1)
        return out


class Exponential(Model):
    """Single exponential model: ``y = a * exp(b * x) + c``."""

    name = "exponential"
    formula = "a * exp(b * x) + c"
    param_names = ("a", "b", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a = params[:, 0:1]
        b = params[:, 1:2]
        c = params[:, 2:3]
        return a * _safe_exp(b * x) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a = params[:, 0:1]
        b = params[:, 1:2]
        e = _safe_exp(b * x)
        da = e
        db = a * x * e
        dc = np.ones_like(e)
        return np.stack([da, db, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        x_min = np.nanmin(x_b, axis=1)
        x_max = np.nanmax(x_b, axis=1)
        dx = np.maximum(x_max - x_min, 1e-6)

        y_start = y[:, 0]
        y_end = y[:, -1]
        y_min = np.nanmin(y, axis=1)
        y_max = np.nanmax(y, axis=1)

        # Estimate decay vs growth from endpoints
        decaying = np.abs(y_start - y_min) > np.abs(y_end - y_min)
        c = np.where(decaying, y_end, y_start)
        a = np.where(decaying, y_start - c, y_end - c)
        a = np.where(np.abs(a) < 1e-6, (y_max - y_min) + 1e-3, a)
        b = np.where(decaying, -2.0 / dx, 2.0 / dx)
        # Shift a if x_min != 0 for better scale
        return np.stack([a, b, c], axis=-1)


class DoubleExponential(Model):
    """Bi-exponential model: ``y = a1 * exp(b1 * x) + a2 * exp(b2 * x) + c``."""

    name = "double_exponential"
    formula = "a1 * exp(b1 * x) + a2 * exp(b2 * x) + c"
    param_names = ("a1", "b1", "a2", "b2", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a1, b1, a2, b2, c = (params[:, i : i + 1] for i in range(5))
        return a1 * _safe_exp(b1 * x) + a2 * _safe_exp(b2 * x) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a1, b1, a2, b2 = (params[:, i : i + 1] for i in range(4))
        e1 = _safe_exp(b1 * x)
        e2 = _safe_exp(b2 * x)
        return np.stack([e1, a1 * x * e1, e2, a2 * x * e2, np.ones_like(e1)], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        dx = np.maximum(np.nanmax(x_b, axis=1) - np.nanmin(x_b, axis=1), 1e-6)
        c = y[:, -1]
        amp = y[:, 0] - c
        amp = np.where(np.abs(amp) < 1e-6, np.nanmax(y, axis=1) - np.nanmin(y, axis=1) + 1e-3, amp)
        return np.stack([0.6 * amp, -1.0 / dx, 0.4 * amp, -5.0 / dx, c], axis=-1)


class Power(Model):
    """Power-law model: ``y = a * x^b + c`` (for ``x > 0``)."""

    name = "power"
    formula = "a * x^b + c"
    param_names = ("a", "b", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a, b, c = params[:, 0:1], params[:, 1:2], params[:, 2:3]
        x_pos = np.maximum(x, 1e-12)
        return a * np.power(x_pos, b) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        a, b = params[:, 0:1], params[:, 1:2]
        x_pos = np.maximum(x, 1e-12)
        xb = np.power(x_pos, b)
        da = xb
        db = a * xb * np.log(x_pos)
        dc = np.ones_like(xb)
        return np.stack([da, db, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        b_size = y.shape[0]
        c = np.nanmin(y, axis=1) * 0.9
        a = np.maximum(np.nanmax(y, axis=1) - c, 1e-3)
        b = np.full(b_size, 0.5, dtype=np.float64)
        return np.stack([a, b, c], axis=-1)


class Gaussian(Model):
    """Gaussian peak model: ``y = A * exp(-0.5 * ((x - mu) / sigma)^2) + c``."""

    name = "gaussian"
    formula = "A * exp(-0.5 * ((x - mu) / sigma)^2) + c"
    param_names = ("A", "mu", "sigma", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        mu = params[:, 1:2]
        sigma = np.where(np.abs(params[:, 2:3]) > 1e-12, params[:, 2:3], 1e-12)
        c = params[:, 3:4]
        z = (x - mu) / sigma
        return amp * _safe_exp(-0.5 * z * z) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        mu = params[:, 1:2]
        sigma = np.where(np.abs(params[:, 2:3]) > 1e-12, params[:, 2:3], 1e-12)
        z = (x - mu) / sigma
        e = _safe_exp(-0.5 * z * z)
        dA = e
        dmu = amp * e * (z / sigma)
        dsigma = amp * e * (z * z / sigma)
        dc = np.ones_like(e)
        return np.stack([dA, dmu, dsigma, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        # 3-point median filter suppresses single-pixel cosmic-ray spikes in peak detection
        if y.shape[1] >= 3:
            y_med = y.copy()
            y_med[:, 1:-1] = np.median(
                np.stack([y[:, :-2], y[:, 1:-1], y[:, 2:]], axis=-1), axis=-1
            )
        else:
            y_med = y
        c = np.nanpercentile(y_med, 10, axis=1)
        y_adj = y_med - c[:, None]
        peak_idx = np.nanargmax(np.abs(y_adj), axis=1)
        rows = np.arange(y.shape[0])
        amp = y_adj[rows, peak_idx]
        mu = x_b[rows, peak_idx]
        # Estimate sigma from half-maximum width
        half_mask = np.abs(y_adj) >= 0.5 * np.abs(amp)[:, None]
        x_span = np.nanmax(x_b, axis=1) - np.nanmin(x_b, axis=1)
        n_half = np.maximum(np.sum(half_mask, axis=1), 1)
        fwhm = (n_half / max(y.shape[1], 1)) * x_span
        sigma = np.maximum(fwhm / 2.35482, x_span * 0.02 + 1e-6)
        return np.stack([amp, mu, sigma, c], axis=-1)


class Lorentzian(Model):
    """Lorentzian (Cauchy) peak: ``y = A * gamma^2 / ((x - x0)^2 + gamma^2) + c``."""

    name = "lorentzian"
    formula = "A * gamma^2 / ((x - x0)^2 + gamma^2) + c"
    param_names = ("A", "x0", "gamma", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        x0 = params[:, 1:2]
        gamma = np.where(np.abs(params[:, 2:3]) > 1e-12, params[:, 2:3], 1e-12)
        c = params[:, 3:4]
        dx = x - x0
        g2 = gamma * gamma
        return amp * g2 / (dx * dx + g2) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        x0 = params[:, 1:2]
        gamma = np.where(np.abs(params[:, 2:3]) > 1e-12, params[:, 2:3], 1e-12)
        dx = x - x0
        g2 = gamma * gamma
        denom = dx * dx + g2
        denom2 = denom * denom
        dA = g2 / denom
        dx0 = 2.0 * amp * g2 * dx / denom2
        dgamma = 2.0 * amp * gamma * dx * dx / denom2
        dc = np.ones_like(dA)
        return np.stack([dA, dx0, dgamma, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g_guess = Gaussian().guess(x, y)
        # Convert Gaussian sigma to Lorentzian HWHM gamma
        g_guess[:, 2] = np.maximum(g_guess[:, 2] * 1.17741, 1e-6)
        return g_guess


class Logistic(Model):
    """4-parameter Logistic / Sigmoid: ``y = L / (1 + exp(-k * (x - x0))) + c``."""

    name = "logistic"
    formula = "L / (1 + exp(-k * (x - x0))) + c"
    param_names = ("L", "k", "x0", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        L, k, x0, c = (params[:, i : i + 1] for i in range(4))
        s = 1.0 / (1.0 + _safe_exp(-k * (x - x0)))
        return L * s + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        L, k, x0 = (params[:, i : i + 1] for i in range(3))
        dx = x - x0
        s = 1.0 / (1.0 + _safe_exp(-k * dx))
        ds = s * (1.0 - s)
        dL = s
        dk = L * ds * dx
        dx0 = -L * ds * k
        dc = np.ones_like(s)
        return np.stack([dL, dk, dx0, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        c = np.nanmin(y, axis=1)
        L = np.maximum(np.nanmax(y, axis=1) - c, 1e-3)
        mid = c + 0.5 * L
        mid_idx = np.nanargmin(np.abs(y - mid[:, None]), axis=1)
        rows = np.arange(y.shape[0])
        x0 = x_b[rows, mid_idx]
        x_span = np.maximum(np.nanmax(x_b, axis=1) - np.nanmin(x_b, axis=1), 1e-6)
        # Sign of k from trend
        increasing = y[:, -1] >= y[:, 0]
        k = np.where(increasing, 6.0 / x_span, -6.0 / x_span)
        return np.stack([L, k, x0, c], axis=-1)


class Sine(Model):
    """Sinusoidal model: ``y = A * sin(omega * x + phi) + c``."""

    name = "sine"
    formula = "A * sin(omega * x + phi) + c"
    param_names = ("A", "omega", "phi", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, omega, phi, c = (params[:, i : i + 1] for i in range(4))
        return amp * np.sin(omega * x + phi) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, omega, phi = (params[:, i : i + 1] for i in range(3))
        arg = omega * x + phi
        s = np.sin(arg)
        cs = np.cos(arg)
        return np.stack([s, amp * x * cs, amp * cs, np.ones_like(s)], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        c = np.nanmean(y, axis=1)
        y_centered = y - c[:, None]
        amp = np.maximum(0.5 * (np.nanmax(y_centered, axis=1) - np.nanmin(y_centered, axis=1)), 1e-3)

        # Estimate dominant frequency via FFT on uniformly-sampled assumption
        n_pts = y.shape[1]
        dx = np.maximum((x_b[:, -1] - x_b[:, 0]) / max(n_pts - 1, 1), 1e-9)
        spec = np.abs(np.fft.rfft(np.nan_to_num(y_centered), axis=1))
        if spec.shape[1] > 1:
            spec[:, 0] = 0.0
            dom_bin = np.argmax(spec, axis=1)
            freq = dom_bin / (n_pts * dx)
            omega = np.maximum(2.0 * np.pi * freq, 1e-3)
        else:
            omega = np.ones(y.shape[0], dtype=np.float64)

        phi = np.zeros(y.shape[0], dtype=np.float64)
        return np.stack([amp, omega, phi, c], axis=-1)


class PseudoVoigt(Model):
    """Pseudo-Voigt peak (linear Gaussian + Lorentzian mix for XRD/XPS/Raman).

    ``y = A * (eta * L(x) + (1 - eta) * G(x)) + c``
    where ``L(x) = gamma^2 / ((x - x0)^2 + gamma^2)`` and
    ``G(x) = exp(-ln(2) * ((x - x0) / gamma)^2)``.
    """

    name = "voigt"
    formula = "A * (eta * gamma^2 / ((x - x0)^2 + gamma^2) + (1 - eta) * exp(-ln(2) * ((x - x0) / gamma)^2)) + c"
    param_names = ("A", "x0", "gamma", "eta", "c")
    _LN2 = float(np.log(2.0))

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        x0 = params[:, 1:2]
        gamma = np.where(np.abs(params[:, 2:3]) > 1e-12, params[:, 2:3], 1e-12)
        eta = params[:, 3:4]
        c = params[:, 4:5]
        r = (x - x0) / gamma
        r2 = r * r
        lor = 1.0 / (1.0 + r2)
        gau = _safe_exp(-self._LN2 * r2)
        return amp * (eta * lor + (1.0 - eta) * gau) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        x0 = params[:, 1:2]
        gamma = np.where(np.abs(params[:, 2:3]) > 1e-12, params[:, 2:3], 1e-12)
        eta = params[:, 3:4]
        r = (x - x0) / gamma
        r2 = r * r
        lor = 1.0 / (1.0 + r2)
        gau = _safe_exp(-self._LN2 * r2)

        dA = eta * lor + (1.0 - eta) * gau
        dL_dx0 = (2.0 * r / gamma) * (lor * lor)
        dG_dx0 = (2.0 * self._LN2 * r / gamma) * gau
        dx0 = amp * (eta * dL_dx0 + (1.0 - eta) * dG_dx0)

        dL_dg = (2.0 * r2 / gamma) * (lor * lor)
        dG_dg = (2.0 * self._LN2 * r2 / gamma) * gau
        dgamma = amp * (eta * dL_dg + (1.0 - eta) * dG_dg)

        deta = amp * (lor - gau)
        dc = np.ones_like(dA)
        return np.stack([dA, dx0, dgamma, deta, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        lor_g = Lorentzian().guess(x, y)  # (B, 4): A, x0, gamma, c
        eta = np.full((y.shape[0], 1), 0.5, dtype=np.float64)
        return np.concatenate([lor_g[:, :3], eta, lor_g[:, 3:4]], axis=1)

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([-np.inf, -np.inf, 1e-8, 0.0, -np.inf], dtype=np.float64),
            np.array([np.inf, np.inf, np.inf, 1.0, np.inf], dtype=np.float64),
        )


class DampedSine(Model):
    """Damped oscillation: ``y = A * exp(-gamma * x) * sin(omega * x + phi) + c``."""

    name = "damped_sine"
    formula = "A * exp(-gamma * x) * sin(omega * x + phi) + c"
    param_names = ("A", "gamma", "omega", "phi", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, gamma, omega, phi, c = (params[:, i : i + 1] for i in range(5))
        return amp * _safe_exp(-gamma * x) * np.sin(omega * x + phi) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, gamma, omega, phi = (params[:, i : i + 1] for i in range(4))
        e = _safe_exp(-gamma * x)
        arg = omega * x + phi
        s = np.sin(arg)
        cs = np.cos(arg)
        return np.stack([e * s, -amp * x * e * s, amp * x * e * cs, amp * e * cs, np.ones_like(e)], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        s_guess = Sine().guess(x, y)  # A, omega, phi, c
        x_b = np.broadcast_to(x, y.shape)
        x_span = np.maximum(np.nanmax(x_b, axis=1) - np.nanmin(x_b, axis=1), 1e-6)
        gamma = 1.0 / x_span
        return np.stack([s_guess[:, 0], gamma, s_guess[:, 1], s_guess[:, 2], s_guess[:, 3]], axis=-1)


class MichaelisMenten(Model):
    """Enzyme kinetics model: ``y = Vmax * x / (Km + x)``."""

    name = "michaelis_menten"
    formula = "Vmax * x / (Km + x)"
    param_names = ("Vmax", "Km")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        vmax = params[:, 0:1]
        km = params[:, 1:2]
        denom = np.where(np.abs(km + x) > 1e-12, km + x, 1e-12)
        return vmax * x / denom

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        vmax = params[:, 0:1]
        km = params[:, 1:2]
        denom = np.where(np.abs(km + x) > 1e-12, km + x, 1e-12)
        dv = x / denom
        dkm = -vmax * x / (denom * denom)
        return np.stack([dv, dkm], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        vmax = np.maximum(np.nanmax(y, axis=1) * 1.1, 1e-3)
        half_idx = np.nanargmin(np.abs(y - 0.5 * vmax[:, None]), axis=1)
        km = np.maximum(x_b[np.arange(y.shape[0]), half_idx], 1e-3)
        return np.stack([vmax, km], axis=-1)


class MultiPeak(Model):
    """Superposition of ``n_peaks`` peaks + shared constant baseline ``c``.

    Supports ``peak_type`` in ``{"gaussian", "lorentzian", "voigt"}``.
    Uses greedy residual peak-finding for automatic multi-peak initial guesses.
    """

    _PEAK_FACTORIES: dict[str, Callable[[], Model]] = {
        "gaussian": Gaussian,
        "gauss": Gaussian,
        "lorentzian": Lorentzian,
        "lorentz": Lorentzian,
        "voigt": PseudoVoigt,
        "pseudo_voigt": PseudoVoigt,
    }

    def __init__(self, n_peaks: int = 2, peak_type: str = "gaussian") -> None:
        if n_peaks < 1 or n_peaks > 12:
            raise ValueError("n_peaks must be between 1 and 12.")
        key = peak_type.lower().strip()
        if key not in self._PEAK_FACTORIES:
            raise ValueError(f"Unsupported peak_type {peak_type!r}. Choose from gaussian, lorentzian, voigt.")
        self.n_peaks = int(n_peaks)
        self._base_model = self._PEAK_FACTORIES[key]()
        self.peak_type = self._base_model.name
        self.name = f"{self.peak_type}{self.n_peaks}"
        # Base model's last parameter is always offset 'c'
        self._per_peak = self._base_model.n_params - 1
        base_pnames = self._base_model.param_names[:-1]
        names: list[str] = []
        for k in range(1, self.n_peaks + 1):
            names.extend(f"{p}{k}" for p in base_pnames)
        names.append("c")
        self.param_names = tuple(names)
        self.formula = f"sum_{{k=1}}^{{{self.n_peaks}}} {self.peak_type}_k(x) + c"

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        b_size = params.shape[0]
        total = np.broadcast_to(params[:, -1:], (b_size, x.shape[1])).copy()
        zero_c = np.zeros((b_size, 1), dtype=np.float64)
        for k in range(self.n_peaks):
            s = k * self._per_peak
            p_k = np.concatenate([params[:, s : s + self._per_peak], zero_c], axis=1)
            total += self._base_model.eval(x, p_k)
        return total

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        b_size = params.shape[0]
        n_pts = x.shape[1]
        jac = np.empty((b_size, n_pts, self.n_params), dtype=np.float64)
        zero_c = np.zeros((b_size, 1), dtype=np.float64)
        for k in range(self.n_peaks):
            s = k * self._per_peak
            p_k = np.concatenate([params[:, s : s + self._per_peak], zero_c], axis=1)
            j_k = self._base_model.jacobian(x, p_k)
            assert j_k is not None
            jac[:, :, s : s + self._per_peak] = j_k[:, :, :-1]
        jac[:, :, -1] = 1.0
        return jac

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Greedy residual peak-finding for all curves in the batch."""
        b_size = y.shape[0]
        c0 = np.nanpercentile(y, 10, axis=1)
        residual = y - c0[:, None]
        zero_c = np.zeros((b_size, 1), dtype=np.float64)
        out = np.empty((b_size, self.n_params), dtype=np.float64)

        for k in range(self.n_peaks):
            g_k = self._base_model.guess(x, residual)
            # Zero out offset when evaluating single peak contribution
            p_k = np.concatenate([g_k[:, :-1], zero_c], axis=1)
            s = k * self._per_peak
            out[:, s : s + self._per_peak] = g_k[:, :-1]
            residual = residual - self._base_model.eval(x, p_k)

        out[:, -1] = c0
        return out

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        base_b = self._base_model.default_bounds()
        if base_b is None:
            return None
        b_lo, b_hi = base_b
        lows = np.concatenate([np.tile(b_lo[:-1], self.n_peaks), b_lo[-1:]])
        highs = np.concatenate([np.tile(b_hi[:-1], self.n_peaks), b_hi[-1:]])
        return lows, highs


# Safe functions allowed in CustomModel.from_expression
_SAFE_FUNCS: dict[str, Any] = {
    "exp": _safe_exp,
    "log": lambda z: np.log(np.maximum(z, 1e-12)),
    "log10": lambda z: np.log10(np.maximum(z, 1e-12)),
    "sqrt": lambda z: np.sqrt(np.maximum(z, 0.0)),
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "arctan": np.arctan,
    "pi": np.pi,
    "e": np.e,
}

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _validate_expression_ast(expr: str) -> tuple[ast.Expression, list[str]]:
    """Parse and validate a math expression, returning AST and inferred variable names."""
    normalized = expr.replace("^", "**")
    tree = ast.parse(normalized, mode="eval")
    name_nodes: list[tuple[int, int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Unsupported syntax in expression: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError(
                    f"Unsupported function call in expression. Allowed: {sorted(_SAFE_FUNCS)}"
                )
        elif isinstance(node, ast.Name):
            name = node.id
            if name not in _SAFE_FUNCS and name != "x":
                name_nodes.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), name))

    # Preserve intuitive left-to-right source order of parameters
    name_nodes.sort(key=lambda item: (item[0], item[1]))
    identifiers: list[str] = []
    seen: set[str] = set()
    for _, _, name in name_nodes:
        if name not in seen:
            seen.add(name)
            identifiers.append(name)

    return tree, identifiers


class CustomModel(Model):
    """User-defined model from either a Python callable or a safe math expression."""

    def __init__(
        self,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        param_names: tuple[str, ...] | list[str],
        jac: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        name: str = "custom",
        formula: str = "custom(x, params)",
        guess_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self._func = func
        self._jac = jac
        self._guess_fn = guess_fn
        self.param_names = tuple(param_names)
        self.name = name
        self.formula = formula

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        return np.asarray(self._func(x, params), dtype=np.float64)

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray | None:
        if self._jac is None:
            return None
        return np.asarray(self._jac(x, params), dtype=np.float64)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self._guess_fn is not None:
            return np.asarray(self._guess_fn(x, y), dtype=np.float64)
        return np.ones((y.shape[0], self.n_params), dtype=np.float64)

    @classmethod
    def from_expression(
        cls,
        expr: str,
        param_names: list[str] | tuple[str, ...] | None = None,
        name: str = "custom",
    ) -> CustomModel:
        """Create a safe vectorized model from a math string like ``'a * exp(-b * x) + c'``."""
        tree, inferred = _validate_expression_ast(expr)
        p_names = tuple(param_names) if param_names is not None else tuple(inferred)
        if not p_names:
            raise ValueError(f"No parameters found in expression {expr!r}.")
        code = compile(tree, "<batchfit-expr>", "eval")

        def _eval(x: np.ndarray, params: np.ndarray) -> np.ndarray:
            env: dict[str, Any] = dict(_SAFE_FUNCS)
            env["x"] = x
            for idx, pname in enumerate(p_names):
                env[pname] = params[:, idx : idx + 1]
            out = eval(code, {"__builtins__": {}}, env)  # noqa: S307
            return np.broadcast_to(np.asarray(out, dtype=np.float64), (params.shape[0], x.shape[1])).copy()

        return cls(func=_eval, param_names=p_names, name=name, formula=expr.strip())

    @classmethod
    def from_callable(
        cls,
        fn: Callable[..., np.ndarray],
        param_names: list[str] | tuple[str, ...] | None = None,
        jac: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        name: str = "custom",
    ) -> CustomModel:
        """Wrap a standard ``f(x, p0, p1, ...)`` callable into a batched Model.

        Supports scipy-style signatures ``def f(x, a, b, c): return a * np.exp(b * x) + c``.
        """
        import inspect

        sig = inspect.signature(fn)
        arg_names = list(sig.parameters.keys())
        if param_names is None:
            if len(arg_names) < 2:
                raise ValueError("Callable must accept at least (x, param0).")
            p_names = tuple(arg_names[1:])
        else:
            p_names = tuple(param_names)

        def _eval(x: np.ndarray, params: np.ndarray) -> np.ndarray:
            cols = [params[:, i : i + 1] for i in range(len(p_names))]
            out = fn(x, *cols)
            return np.broadcast_to(np.asarray(out, dtype=np.float64), (params.shape[0], x.shape[1])).copy()

        return cls(
            func=_eval,
            param_names=p_names,
            jac=jac,
            name=name or getattr(fn, "__name__", "custom"),
            formula=f"{getattr(fn, '__name__', 'f')}(x, {', '.join(p_names)})",
        )


class Hill(Model):
    """4-parameter Hill dose-response / binding equation: ``c + A * x^n / (K^n + x^n)``."""

    name = "hill"
    formula = "c + A * x^n / (K^n + x^n)"
    param_names = ("A", "K", "n", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, K, n, c = (params[:, i : i + 1] for i in range(4))
        xp = np.maximum(x, 1e-12)
        Kp = np.maximum(K, 1e-12)
        xn = np.power(xp, n)
        Kn = np.power(Kp, n)
        return c + amp * xn / (Kn + xn)

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, K, n = (params[:, i : i + 1] for i in range(3))
        xp = np.maximum(x, 1e-12)
        Kp = np.maximum(K, 1e-12)
        xn = np.power(xp, n)
        Kn = np.power(Kp, n)
        denom = Kn + xn
        frac = xn / denom
        dA = frac
        dK = -amp * xn * n * np.power(Kp, n - 1.0) / (denom * denom)
        dn = amp * xn * Kn * (np.log(xp) - np.log(Kp)) / (denom * denom)
        dc = np.ones_like(frac)
        return np.stack([dA, dK, dn, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        c = np.nanmin(y, axis=1)
        amp = np.maximum(np.nanmax(y, axis=1) - c, 1e-3)
        mid = c + 0.5 * amp
        mid_idx = np.nanargmin(np.abs(y - mid[:, None]), axis=1)
        K = np.maximum(x_b[np.arange(y.shape[0]), mid_idx], 1e-3)
        n = np.full(y.shape[0], 1.5, dtype=np.float64)
        return np.stack([amp, K, n, c], axis=-1)

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([-np.inf, 1e-9, 0.05, -np.inf], dtype=np.float64),
            np.array([np.inf, np.inf, 20.0, np.inf], dtype=np.float64),
        )


class Arrhenius(Model):
    """Arrhenius reaction rate / conductivity: ``A * exp(-b / x) + c`` (``b = Ea / R``)."""

    name = "arrhenius"
    formula = "A * exp(-b / x) + c"
    param_names = ("A", "b", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, b, c = (params[:, i : i + 1] for i in range(3))
        xp = np.where(np.abs(x) > 1e-12, x, 1e-12)
        return amp * _safe_exp(-b / xp) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, b = params[:, 0:1], params[:, 1:2]
        xp = np.where(np.abs(x) > 1e-12, x, 1e-12)
        e = _safe_exp(-b / xp)
        return np.stack([e, -amp * e / xp, np.ones_like(e)], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        c = np.nanmin(y, axis=1) * 0.9
        y_span = np.maximum(np.nanmax(y, axis=1) - c, 1e-3)
        x_med = np.maximum(np.nanmedian(x_b, axis=1), 1e-3)
        b = x_med
        amp = y_span * np.e
        return np.stack([amp, b, c], axis=-1)


class StretchedExponential(Model):
    """Kohlrausch-Williams-Watts (KWW) stretched exponential: ``A * exp(-(x / tau)^beta) + c``."""

    name = "stretched_exp"
    formula = "A * exp(-(x / tau)^beta) + c"
    param_names = ("A", "tau", "beta", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, tau, beta, c = (params[:, i : i + 1] for i in range(4))
        xp = np.maximum(x, 1e-12)
        tp = np.maximum(tau, 1e-12)
        u = np.power(xp / tp, beta)
        return amp * _safe_exp(-u) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, tau, beta = (params[:, i : i + 1] for i in range(3))
        xp = np.maximum(x, 1e-12)
        tp = np.maximum(tau, 1e-12)
        ratio = xp / tp
        u = np.power(ratio, beta)
        e = _safe_exp(-u)
        dA = e
        dtau = amp * e * u * (beta / tp)
        dbeta = -amp * e * u * np.log(ratio)
        dc = np.ones_like(e)
        return np.stack([dA, dtau, dbeta, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        c = y[:, -1]
        amp = np.where(np.abs(y[:, 0] - c) > 1e-6, y[:, 0] - c, np.nanmax(y, axis=1) - np.nanmin(y, axis=1) + 1e-3)
        tau = np.maximum(0.35 * (np.nanmax(x_b, axis=1) - np.nanmin(x_b, axis=1)), 1e-3)
        beta = np.full(y.shape[0], 0.8, dtype=np.float64)
        return np.stack([amp, tau, beta, c], axis=-1)

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([-np.inf, 1e-9, 0.05, -np.inf], dtype=np.float64),
            np.array([np.inf, np.inf, 5.0, np.inf], dtype=np.float64),
        )


class Weibull(Model):
    """Weibull cumulative growth / reliability curve: ``A * (1 - exp(-(x / lam)^k)) + c``."""

    name = "weibull"
    formula = "A * (1 - exp(-(x / lam)^k)) + c"
    param_names = ("A", "lam", "k", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, lam, k, c = (params[:, i : i + 1] for i in range(4))
        xp = np.maximum(x, 1e-12)
        lp = np.maximum(lam, 1e-12)
        u = np.power(xp / lp, k)
        return amp * (1.0 - _safe_exp(-u)) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, lam, k = (params[:, i : i + 1] for i in range(3))
        xp = np.maximum(x, 1e-12)
        lp = np.maximum(lam, 1e-12)
        ratio = xp / lp
        u = np.power(ratio, k)
        e = _safe_exp(-u)
        dA = 1.0 - e
        dlam = -amp * e * u * (k / lp)
        dk = amp * e * u * np.log(ratio)
        dc = np.ones_like(e)
        return np.stack([dA, dlam, dk, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_b = np.broadcast_to(x, y.shape)
        c = np.nanmin(y, axis=1)
        amp = np.maximum(np.nanmax(y, axis=1) - c, 1e-3)
        lam = np.maximum(0.5 * (np.nanmax(x_b, axis=1) + np.nanmin(x_b, axis=1)), 1e-3)
        k = np.full(y.shape[0], 1.5, dtype=np.float64)
        return np.stack([amp, lam, k, c], axis=-1)

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([-np.inf, 1e-9, 0.1, -np.inf], dtype=np.float64),
            np.array([np.inf, np.inf, 15.0, np.inf], dtype=np.float64),
        )


class AsymmetricGaussian(Model):
    """Bi-Gaussian asymmetric peak (HPLC / chromatography): separate left/right widths."""

    name = "skew_gaussian"
    formula = "A * exp(-0.5 * ((x - mu) / (sigma_l if x < mu else sigma_r))^2) + c"
    param_names = ("A", "mu", "sigma_l", "sigma_r", "c")

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, mu, sl, sr, c = (params[:, i : i + 1] for i in range(5))
        sl = np.where(np.abs(sl) > 1e-12, sl, 1e-12)
        sr = np.where(np.abs(sr) > 1e-12, sr, 1e-12)
        sig = np.where(x < mu, sl, sr)
        z = (x - mu) / sig
        return amp * _safe_exp(-0.5 * z * z) + c

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, mu, sl, sr = (params[:, i : i + 1] for i in range(4))
        sl = np.where(np.abs(sl) > 1e-12, sl, 1e-12)
        sr = np.where(np.abs(sr) > 1e-12, sr, 1e-12)
        left = x < mu
        sig = np.where(left, sl, sr)
        z = (x - mu) / sig
        e = _safe_exp(-0.5 * z * z)
        dA = e
        dmu = amp * e * (z / sig)
        dsl = np.where(left, amp * e * (z * z / sl), 0.0)
        dsr = np.where(left, 0.0, amp * e * (z * z / sr))
        dc = np.ones_like(e)
        return np.stack([dA, dmu, dsl, dsr, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = Gaussian().guess(x, y)  # A, mu, sigma, c
        return np.stack([g[:, 0], g[:, 1], g[:, 2], g[:, 2], g[:, 3]], axis=-1)


class Fourier(Model):
    """MATLAB cftool-style Fourier series: ``a0 + sum_{k=1}^K (ak*cos(k*w*x) + bk*sin(k*w*x))``."""

    def __init__(self, order: int = 2) -> None:
        if order < 1 or order > 8:
            raise ValueError("Fourier order must be between 1 and 8.")
        self.order = int(order)
        self.name = f"fourier{self.order}"
        names = ["a0"]
        for k in range(1, self.order + 1):
            names.extend([f"a{k}", f"b{k}"])
        names.append("w")
        self.param_names = tuple(names)
        self.formula = f"a0 + sum_{{k=1}}^{{{self.order}}} (ak*cos(k*w*x) + bk*sin(k*w*x))"

    def eval(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        w = params[:, -1:]
        res = np.broadcast_to(params[:, 0:1], (params.shape[0], x.shape[1])).copy()
        for k in range(1, self.order + 1):
            ak = params[:, 2 * k - 1 : 2 * k]
            bk = params[:, 2 * k : 2 * k + 1]
            arg = k * w * x
            res += ak * np.cos(arg) + bk * np.sin(arg)
        return res

    def jacobian(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        b_size = params.shape[0]
        n_pts = x.shape[1]
        w = params[:, -1:]
        jac = np.empty((b_size, n_pts, self.n_params), dtype=np.float64)
        jac[:, :, 0] = 1.0
        dw = np.zeros((b_size, n_pts), dtype=np.float64)
        for k in range(1, self.order + 1):
            ak = params[:, 2 * k - 1 : 2 * k]
            bk = params[:, 2 * k : 2 * k + 1]
            arg = k * w * x
            cs = np.cos(arg)
            sn = np.sin(arg)
            jac[:, :, 2 * k - 1] = cs
            jac[:, :, 2 * k] = sn
            dw += k * x * (-ak * sn + bk * cs)
        jac[:, :, -1] = dw
        return jac

    def guess(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        s_g = Sine().guess(x, y)  # A, omega, phi, c
        b_size = y.shape[0]
        out = np.zeros((b_size, self.n_params), dtype=np.float64)
        out[:, 0] = s_g[:, 3]
        out[:, 1] = 0.0
        out[:, 2] = s_g[:, 0]
        out[:, -1] = s_g[:, 1]
        return out


MODEL_REGISTRY: dict[str, Callable[[], Model]] = {
    "linear": Linear,
    "poly1": lambda: Polynomial(1),
    "poly2": lambda: Polynomial(2),
    "poly3": lambda: Polynomial(3),
    "poly4": lambda: Polynomial(4),
    "exponential": Exponential,
    "exp": Exponential,
    "double_exponential": DoubleExponential,
    "exp2": DoubleExponential,
    "power": Power,
    "gaussian": Gaussian,
    "gauss": Gaussian,
    "lorentzian": Lorentzian,
    "lorentz": Lorentzian,
    "voigt": PseudoVoigt,
    "pseudo_voigt": PseudoVoigt,
    "gaussian2": lambda: MultiPeak(2, "gaussian"),
    "gaussian3": lambda: MultiPeak(3, "gaussian"),
    "lorentzian2": lambda: MultiPeak(2, "lorentzian"),
    "voigt2": lambda: MultiPeak(2, "voigt"),
    "logistic": Logistic,
    "sigmoid": Logistic,
    "sine": Sine,
    "sin": Sine,
    "damped_sine": DampedSine,
    "michaelis_menten": MichaelisMenten,
    "mm": MichaelisMenten,
    "hill": Hill,
    "arrhenius": Arrhenius,
    "stretched_exp": StretchedExponential,
    "kww": StretchedExponential,
    "weibull": Weibull,
    "skew_gaussian": AsymmetricGaussian,
    "bigaussian": AsymmetricGaussian,
    "fourier1": lambda: Fourier(1),
    "fourier2": lambda: Fourier(2),
    "fourier3": lambda: Fourier(3),
}


def list_models() -> list[str]:
    """Return canonical names of all built-in 1D models."""
    return [
        "linear",
        "poly2",
        "poly3",
        "poly4",
        "exponential",
        "double_exponential",
        "stretched_exp",
        "power",
        "gaussian",
        "lorentzian",
        "voigt",
        "skew_gaussian",
        "gaussian2",
        "gaussian3",
        "lorentzian2",
        "voigt2",
        "logistic",
        "hill",
        "michaelis_menten",
        "weibull",
        "arrhenius",
        "sine",
        "damped_sine",
        "fourier2",
    ]


def get_model(model: str | Model | Callable[..., np.ndarray]) -> Model:
    """Resolve a model name, expression string, Model instance, or Python callable."""
    if isinstance(model, Model):
        return model
    if callable(model):
        return CustomModel.from_callable(model)
    if isinstance(model, str):
        key = model.strip().lower()
        if key in MODEL_REGISTRY:
            return MODEL_REGISTRY[key]()
        m_poly = re.fullmatch(r"poly(\d+)", key)
        if m_poly:
            return Polynomial(int(m_poly.group(1)))
        m_peak = re.fullmatch(r"(gaussian|gauss|lorentzian|lorentz|voigt)(\d+)", key)
        if m_peak:
            return MultiPeak(n_peaks=int(m_peak.group(2)), peak_type=m_peak.group(1))
        m_four = re.fullmatch(r"fourier(\d+)", key)
        if m_four:
            return Fourier(order=int(m_four.group(1)))
        # Treat any other string containing 'x' or operators as a custom formula
        return CustomModel.from_expression(model)
    raise TypeError(f"Unsupported model type: {type(model).__name__}")
