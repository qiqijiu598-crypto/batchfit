"""High-level ergonomic API for single-curve and batch curve fitting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from batchfit.backends import NumPyBackend, TorchBackend
from batchfit.codegen import generate_code
from batchfit.models import Model, get_model
from batchfit.solver import LMSolverResult, _numerical_jacobian, batched_lm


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

    def confidence_band(
        self,
        x_new: np.ndarray,
        sigma_level: float = 1.959963984540054,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Delta-method functional confidence band ``(y_pred, lower, upper)``.

        Uses ``Var(y_hat(x)) = diag(J(x) @ pcov @ J(x)^T)``. Default ``sigma_level``
        corresponds to the 95% confidence band.
        """
        x_arr = np.asarray(x_new, dtype=np.float64)
        x_2d = x_arr[None, :] if x_arr.ndim == 1 else x_arr
        y_pred = self.model.eval(x_2d, self._raw.params)
        j = self.model.jacobian(x_2d, self._raw.params)
        if j is None:
            j = _numerical_jacobian(self.model.eval, x_2d, self._raw.params)
        var_y = np.einsum("bmp,bpq,bmq->bm", j, self._raw.pcov, j)
        hw = float(sigma_level) * np.sqrt(np.maximum(var_y, 0.0))
        lo = y_pred - hw
        hi = y_pred + hw
        if self.is_batch:
            return y_pred, lo, hi
        return y_pred[0], lo[0], hi[0]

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
    loss: str = "linear",
    f_scale: float = 1.0,
    n_starts: int = 1,
    start_scale: float = 0.25,
    seed: int = 0,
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
        Built-in model name (e.g. ``"gaussian"``, ``"voigt"``, ``"gaussian2"``),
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
    loss : {"linear", "soft_l1", "huber", "cauchy"}, default="linear"
        Robust loss function for outlier-resistant fitting via vectorized IRLS.
    f_scale : float, default=1.0
        Soft margin between inlier and outlier residuals for robust losses.
    n_starts : int, default=1
        Number of multi-start initializations per curve run in parallel. When
        ``n_starts > 1``, ``n_starts - 1`` perturbed guesses are solved alongside
        ``p0`` and the lowest-cost solution per curve is returned.
    start_scale : float, default=0.25
        Relative perturbation scale used for multi-start initializations.
    seed : int, default=0
        RNG seed for multi-start perturbations.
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
    if p0_arr.ndim == 1:
        p0_2d = np.broadcast_to(p0_arr[None, :], (y_2d.shape[0], p0_arr.shape[0])).copy()
    else:
        p0_2d = p0_arr.copy()

    eff_bounds = bounds if bounds is not None else mdl.default_bounds()

    # Use analytical Jacobian if model provides one
    sample_jac = mdl.jacobian(x_2d[:1, :1], p0_2d[:1])
    jac_fn = mdl.jacobian if sample_jac is not None else None

    if n_starts < 1:
        raise ValueError("n_starts must be >= 1.")

    if n_starts == 1:
        raw = batched_lm(
            func=mdl.eval,
            x=x_arr,
            y=y_2d,
            p0=p0_2d,
            jac=jac_fn,
            bounds=eff_bounds,
            sigma=sigma,
            absolute_sigma=absolute_sigma,
            loss=loss,
            f_scale=f_scale,
            max_iter=max_iter,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            damping_init=damping_init,
            backend=backend,
        )
    else:
        # Vectorized multi-start global optimization: solve (B * K) curves in one batch
        b_size, n_params = p0_2d.shape
        rng = np.random.default_rng(seed)
        scales = np.maximum(np.abs(p0_2d), 0.5) * float(start_scale)
        p0_rep = np.repeat(p0_2d, n_starts, axis=0)
        noise = rng.normal(0.0, 1.0, size=(b_size, n_starts, n_params))
        noise[:, 0, :] = 0.0  # Keep exact initial guess as start #0
        p0_multi = p0_rep + (noise * scales[:, None, :]).reshape(b_size * n_starts, n_params)

        y_multi = np.repeat(y_2d, n_starts, axis=0)
        x_multi = x_arr if x_arr.ndim == 1 else np.repeat(x_arr, n_starts, axis=0)
        sig_multi = None
        if sigma is not None:
            sig_a = np.asarray(sigma, dtype=np.float64)
            sig_multi = sig_a if sig_a.ndim == 1 else np.repeat(sig_a, n_starts, axis=0)

        raw_all = batched_lm(
            func=mdl.eval,
            x=x_multi,
            y=y_multi,
            p0=p0_multi,
            jac=jac_fn,
            bounds=eff_bounds,
            sigma=sig_multi,
            absolute_sigma=absolute_sigma,
            loss=loss,
            f_scale=f_scale,
            max_iter=max_iter,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            damping_init=damping_init,
            backend=backend,
        )

        # Pick lowest weighted_rss start for each original curve
        scores = raw_all.weighted_rss.reshape(b_size, n_starts)
        scores = np.where(np.isfinite(scores), scores, np.inf)
        best_k = np.argmin(scores, axis=1)
        best_idx = np.arange(b_size) * n_starts + best_k
        raw = LMSolverResult(
            params=raw_all.params[best_idx],
            pcov=raw_all.pcov[best_idx],
            perr=raw_all.perr[best_idx],
            ci95=raw_all.ci95[best_idx],
            residuals=raw_all.residuals[best_idx],
            y_hat=raw_all.y_hat[best_idx],
            rss=raw_all.rss[best_idx],
            weighted_rss=raw_all.weighted_rss[best_idx],
            rmse=raw_all.rmse[best_idx],
            mae=raw_all.mae[best_idx],
            r2=raw_all.r2[best_idx],
            adj_r2=raw_all.adj_r2[best_idx],
            aic=raw_all.aic[best_idx],
            bic=raw_all.bic[best_idx],
            n_iter=raw_all.n_iter[best_idx],
            converged=raw_all.converged[best_idx],
            status=raw_all.status[best_idx],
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


@dataclass
class ComparisonResult:
    """Ranked model comparison returned by :func:`batchfit.compare`."""

    criterion: str
    ranked: list[BatchFitResult]

    @property
    def best(self) -> BatchFitResult:
        return self.ranked[0]

    def summary(self) -> str:
        lines = [
            f"batchfit Model Comparison (ranked by {self.criterion.upper()})",
            "-" * 74,
            f"{'Rank':<5} {'Model':<18} {'R²':>10} {'Adj R²':>10} {'RMSE':>10} {'AIC':>10} {'BIC':>10}",
            "-" * 74,
        ]
        for idx, res in enumerate(self.ranked, start=1):
            r2_v = float(np.nanmedian(res.r2)) if res.is_batch else float(res.r2)
            ar2_v = float(np.nanmedian(res.adj_r2)) if res.is_batch else float(res.adj_r2)
            rmse_v = float(np.nanmedian(res.rmse)) if res.is_batch else float(res.rmse)
            aic_v = float(np.nanmedian(res.aic)) if res.is_batch else float(res.aic)
            bic_v = float(np.nanmedian(res.bic)) if res.is_batch else float(res.bic)
            marker = " *" if idx == 1 else ""
            lines.append(
                f"{idx:<5} {res.model.name:<18} {r2_v:>10.5f} {ar2_v:>10.5f} "
                f"{rmse_v:>10.4g} {aic_v:>10.2f} {bic_v:>10.2f}{marker}"
            )
        lines.append("-" * 74)
        lines.append(f"Best model: {self.best.model.name} ({self.best.model.formula})")
        return "\n".join(lines)


def compare(
    x: np.ndarray,
    y: np.ndarray,
    models: list[str | Model] | None = None,
    criterion: str = "bic",
    **fit_kwargs: Any,
) -> ComparisonResult:
    """Fit multiple candidate models and rank them by BIC, AIC, RMSE, or Adj R².

    Parameters
    ----------
    x, y : np.ndarray
        Data arrays (1D single curve or 2D batch).
    models : list of str or Model, optional
        Candidate models to compare. Defaults to a broad scientific suite:
        ``["linear", "poly2", "poly3", "exponential", "gaussian", "lorentzian", "voigt", "logistic"]``.
    criterion : {"bic", "aic", "rmse", "adj_r2", "r2"}, default="bic"
        Metric used to rank models (lower is better for BIC/AIC/RMSE; higher for R²/Adj R²).
    **fit_kwargs
        Extra keyword arguments forwarded to :func:`batchfit.fit`.
    """
    candidates = models or [
        "linear",
        "poly2",
        "poly3",
        "exponential",
        "gaussian",
        "lorentzian",
        "voigt",
        "logistic",
    ]
    crit = criterion.lower().strip()
    if crit not in ("bic", "aic", "rmse", "adj_r2", "r2"):
        raise ValueError(f"Unknown criterion {criterion!r}. Choose from bic, aic, rmse, adj_r2, r2.")

    results: list[BatchFitResult] = []
    for m in candidates:
        results.append(fit(m, x, y, **fit_kwargs))

    def _score(res: BatchFitResult) -> float:
        val = getattr(res, crit)
        s = float(np.nanmedian(val)) if res.is_batch else float(val)
        if not np.isfinite(s):
            return float("inf")
        return -s if crit in ("r2", "adj_r2") else s

    ranked = sorted(results, key=_score)
    return ComparisonResult(criterion=crit, ranked=ranked)
