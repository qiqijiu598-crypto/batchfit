"""High-level ergonomic API for single-curve and batch curve fitting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from batchfit.backends import NumPyBackend, TorchBackend
from batchfit.codegen import generate_code
from batchfit.models import Model, get_model
from batchfit.solver import LMSolverResult, batched_lm


@dataclass
class BatchFitResult:
    """Result object returned by :func:`batchfit.fit`.

    Automatically preserves 1D shapes when fitting a single curve and 2D batch
    shapes when fitting a batch of ``B`` curves.
    """

    model: Model
    is_batch: bool
    x: np.ndarray
    y: np.ndarray
    _raw: LMSolverResult
    backend: str = "numpy"
    bounds: tuple[Any, Any] | None = None
    max_iter: int = 100
    ftol: float = 1e-8

    @property
    def batch_size(self) -> int:
        return int(self._raw.params.shape[0])

    @property
    def param_names(self) -> tuple[str, ...]:
        return self.model.param_names

    @property
    def params(self) -> np.ndarray:
        return self._raw.params if self.is_batch else self._raw.params[0]

    @property
    def pcov(self) -> np.ndarray:
        return self._raw.pcov if self.is_batch else self._raw.pcov[0]

    @property
    def perr(self) -> np.ndarray:
        return self._raw.perr if self.is_batch else self._raw.perr[0]

    @property
    def ci95(self) -> np.ndarray:
        return self._raw.ci95 if self.is_batch else self._raw.ci95[0]

    @property
    def residuals(self) -> np.ndarray:
        return self._raw.residuals if self.is_batch else self._raw.residuals[0]

    @property
    def y_hat(self) -> np.ndarray:
        return self._raw.y_hat if self.is_batch else self._raw.y_hat[0]

    @property
    def rss(self) -> np.ndarray | float:
        return self._raw.rss if self.is_batch else float(self._raw.rss[0])

    @property
    def rmse(self) -> np.ndarray | float:
        return self._raw.rmse if self.is_batch else float(self._raw.rmse[0])

    @property
    def mae(self) -> np.ndarray | float:
        return self._raw.mae if self.is_batch else float(self._raw.mae[0])

    @property
    def r2(self) -> np.ndarray | float:
        return self._raw.r2 if self.is_batch else float(self._raw.r2[0])

    @property
    def adj_r2(self) -> np.ndarray | float:
        return self._raw.adj_r2 if self.is_batch else float(self._raw.adj_r2[0])

    @property
    def aic(self) -> np.ndarray | float:
        return self._raw.aic if self.is_batch else float(self._raw.aic[0])

    @property
    def bic(self) -> np.ndarray | float:
        return self._raw.bic if self.is_batch else float(self._raw.bic[0])

    @property
    def n_iter(self) -> np.ndarray | int:
        return self._raw.n_iter if self.is_batch else int(self._raw.n_iter[0])

    @property
    def converged(self) -> np.ndarray | bool:
        return self._raw.converged if self.is_batch else bool(self._raw.converged[0])

    @property
    def status(self) -> np.ndarray | int:
        return self._raw.status if self.is_batch else int(self._raw.status[0])

    def predict(self, x_new: np.ndarray) -> np.ndarray:
        """Evaluate the fitted model on new ``x_new`` coordinates."""
        x_arr = np.asarray(x_new, dtype=np.float64)
        if x_arr.ndim == 1:
            x_2d = x_arr[None, :]
        elif x_arr.ndim == 2:
            x_2d = x_arr
        else:
            raise ValueError(f"x_new must be 1D or 2D, got shape {x_arr.shape}.")
        y_pred = self.model.eval(x_2d, self._raw.params)
        return y_pred if self.is_batch else y_pred[0]

    def to_dict(self, index: int | None = None) -> dict[str, Any]:
        """Export fitted parameters and metrics as a plain Python dictionary."""
        if not self.is_batch or index is not None:
            idx = 0 if not self.is_batch else int(index)
            return {
                "model": self.model.name,
                "formula": self.model.formula,
                "params": {
                    name: float(self._raw.params[idx, j])
                    for j, name in enumerate(self.param_names)
                },
                "perr": {
                    name: float(self._raw.perr[idx, j])
                    for j, name in enumerate(self.param_names)
                },
                "r2": float(self._raw.r2[idx]),
                "adj_r2": float(self._raw.adj_r2[idx]),
                "rmse": float(self._raw.rmse[idx]),
                "mae": float(self._raw.mae[idx]),
                "aic": float(self._raw.aic[idx]),
                "bic": float(self._raw.bic[idx]),
                "n_iter": int(self._raw.n_iter[idx]),
                "converged": bool(self._raw.converged[idx]),
            }

        out: dict[str, Any] = {
            "curve_index": np.arange(self.batch_size),
            "r2": self._raw.r2,
            "adj_r2": self._raw.adj_r2,
            "rmse": self._raw.rmse,
            "mae": self._raw.mae,
            "aic": self._raw.aic,
            "bic": self._raw.bic,
            "n_iter": self._raw.n_iter,
            "converged": self._raw.converged,
        }
        for j, name in enumerate(self.param_names):
            out[name] = self._raw.params[:, j]
            out[f"{name}_err"] = self._raw.perr[:, j]
        return out

    def to_dataframe(self) -> Any:
        """Export fitted parameters and goodness-of-fit metrics as a pandas DataFrame."""
        try:
            import pandas as pd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "pandas is required for to_dataframe(). Install with: pip install batchfit[ui]"
            ) from exc

        data: dict[str, Any] = {}
        for j, name in enumerate(self.param_names):
            data[name] = self._raw.params[:, j]
            data[f"{name}_err"] = self._raw.perr[:, j]
        data["r2"] = self._raw.r2
        data["adj_r2"] = self._raw.adj_r2
        data["rmse"] = self._raw.rmse
        data["mae"] = self._raw.mae
        data["aic"] = self._raw.aic
        data["bic"] = self._raw.bic
        data["n_iter"] = self._raw.n_iter
        data["converged"] = self._raw.converged
        return pd.DataFrame(data)

    def to_code(self, data_source: str = "data.csv") -> str:
        """Generate a standalone Python script reproducing this fit."""
        return generate_code(
            model=self.model,
            is_batch=self.is_batch,
            bounds=self.bounds,
            max_iter=self.max_iter,
            ftol=self.ftol,
            backend=self.backend,
            data_source=data_source,
        )

    def summary(self, index: int = 0) -> str:
        """Return a human-readable fit report (MATLAB cftool / lmfit style)."""
        lines = [
            f"batchfit Result — Model: {self.model.name} ({self.model.formula})",
            "-" * 68,
        ]
        if self.is_batch:
            conv_rate = 100.0 * float(np.mean(self._raw.converged))
            lines.append(
                f"Batch size: {self.batch_size} | Converged: {int(np.sum(self._raw.converged))}/{self.batch_size} "
                f"({conv_rate:.1f}%) | Median R²: {float(np.nanmedian(self._raw.r2)):.6f} | "
                f"Median RMSE: {float(np.nanmedian(self._raw.rmse)):.4g}"
            )
            lines.append(f"Showing curve #{index}:")
            lines.append("-" * 68)

        idx = 0 if not self.is_batch else int(index)
        lines.append(f"{'Param':<12} {'Value':>14} {'± Std Err':>14} {'95% CI':>26}")
        for j, name in enumerate(self.param_names):
            val = self._raw.params[idx, j]
            err = self._raw.perr[idx, j]
            lo, hi = self._raw.ci95[idx, j]
            lines.append(f"{name:<12} {val:>14.6g} {err:>14.4g}   [{lo:>10.4g}, {hi:>10.4g}]")
        lines.append("-" * 68)
        lines.append(
            f"R² = {self._raw.r2[idx]:.6f} | Adj R² = {self._raw.adj_r2[idx]:.6f} | "
            f"RMSE = {self._raw.rmse[idx]:.4g} | AIC = {self._raw.aic[idx]:.2f} | "
            f"Iters = {int(self._raw.n_iter[idx])} ({'converged' if self._raw.converged[idx] else 'not converged'})"
        )
        return "\n".join(lines)


def fit(
    model: str | Model | Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    p0: np.ndarray | list[float] | None = None,
    bounds: tuple[Any, Any] | None = None,
    sigma: np.ndarray | None = None,
    absolute_sigma: bool = False,
    max_iter: int = 100,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    damping_init: float = 1e-3,
    backend: str | NumPyBackend | TorchBackend = "numpy",
) -> BatchFitResult:
    """Fit a model to a single curve ``(N,)`` or a batch of curves ``(B, N)``.

    Parameters
    ----------
    model : str, Model, or callable
        Built-in model name (e.g. ``"gaussian"``, ``"exponential"``, ``"poly3"``),
        math expression string (e.g. ``"a * exp(-b * x) + c"``), :class:`Model`
        instance, or Python function ``f(x, p0, p1, ...)``.
    x : np.ndarray
        1D array of shape ``(N,)`` or 2D array of shape ``(B, N)``.
    y : np.ndarray
        1D array of shape ``(N,)`` (single curve) or 2D array of shape ``(B, N)`` (batch).
    p0 : array-like, optional
        Initial parameter guess of shape ``(P,)`` or ``(B, P)``. If ``None``,
        uses the model's built-in vectorized auto-guess.
    bounds : tuple of (lower, upper), optional
        Parameter box bounds.
    sigma : np.ndarray, optional
        1-sigma uncertainties for weighted least squares.
    absolute_sigma : bool, default=False
        Whether ``sigma`` represents absolute standard deviations.
    max_iter : int, default=100
        Maximum LM iterations.
    ftol, xtol, gtol : float, default=1e-8
        Convergence tolerances.
    damping_init : float, default=1e-3
        Initial Marquardt damping.
    backend : str or Backend, default="numpy"
        Compute backend (``"numpy"``, ``"torch"``, ``"cuda"``).

    Returns
    -------
    BatchFitResult
    """
    mdl = get_model(model)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if y_arr.ndim == 1:
        is_batch = False
        y_2d = y_arr[None, :]
        x_2d = x_arr[None, :] if x_arr.ndim == 1 else x_arr
    elif y_arr.ndim == 2:
        is_batch = True
        y_2d = y_arr
        x_2d = x_arr[None, :] if x_arr.ndim == 1 else x_arr
    else:
        raise ValueError(f"y must be 1D or 2D, got shape {y_arr.shape}.")

    p0_arr = mdl.guess(x_2d, y_2d) if p0 is None else np.asarray(p0, dtype=np.float64)

    eff_bounds = bounds if bounds is not None else mdl.default_bounds()

    # Use analytical Jacobian if model provides one
    sample_jac = mdl.jacobian(x_2d[:1, :1], p0_arr[:1] if p0_arr.ndim == 2 else p0_arr[None, :])
    jac_fn = mdl.jacobian if sample_jac is not None else None

    raw = batched_lm(
        func=mdl.eval,
        x=x_arr,
        y=y_2d,
        p0=p0_arr,
        jac=jac_fn,
        bounds=eff_bounds,
        sigma=sigma,
        absolute_sigma=absolute_sigma,
        max_iter=max_iter,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        damping_init=damping_init,
        backend=backend,
    )

    backend_name = backend if isinstance(backend, str) else backend.name

    return BatchFitResult(
        model=mdl,
        is_batch=is_batch,
        x=x_arr,
        y=y_arr,
        _raw=raw,
        backend=backend_name,
        bounds=eff_bounds,
        max_iter=max_iter,
        ftol=ftol,
    )
