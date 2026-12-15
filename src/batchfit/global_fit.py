"""Global shared-parameter nonlinear least-squares fitting across multiple curves.

Solves coupled multi-curve fitting problems (OriginPro / lmfit style) where
specified parameters are shared globally across all ``B`` curves while the
remaining parameters vary independently per curve.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from batchfit.models import Model, get_model
from batchfit.solver import batched_lm


@dataclass
class GlobalFitResult:
    """Result returned by :func:`batchfit.fit_global`."""

    model: Model
    shared_param_names: tuple[str, ...]
    local_param_names: tuple[str, ...]
    params: np.ndarray          # (B, P) unpacked full parameter matrix
    perr: np.ndarray            # (B, P) unpacked parameter std errors
    y_hat: np.ndarray           # (B, N)
    residuals: np.ndarray       # (B, N)
    r2: np.ndarray              # (B,)   per-curve R^2
    rmse: np.ndarray            # (B,)   per-curve RMSE
    global_r2: float
    global_rmse: float
    n_iter: int
    converged: bool

    @property
    def batch_size(self) -> int:
        return int(self.params.shape[0])

    @property
    def shared(self) -> dict[str, float]:
        pnames = list(self.model.param_names)
        return {name: float(self.params[0, pnames.index(name)]) for name in self.shared_param_names}

    @property
    def shared_err(self) -> dict[str, float]:
        pnames = list(self.model.param_names)
        return {name: float(self.perr[0, pnames.index(name)]) for name in self.shared_param_names}

    def predict(self, x_new: np.ndarray) -> np.ndarray:
        xa = np.asarray(x_new, dtype=np.float64)
        x_2d = xa[None, :] if xa.ndim == 1 else xa
        return self.model.eval(x_2d, self.params)

    def summary(self) -> str:
        lines = [
            f"batchfit Global Fit Result — Model: {self.model.name} ({self.batch_size} curves)",
            "-" * 68,
            "Shared Parameters:",
        ]
        for name in self.shared_param_names:
            lines.append(f"  {name:<12} = {self.shared[name]:>14.6g} ± {self.shared_err[name]:.4g}")
        lines.append("-" * 68)
        lines.append(
            f"Global R² = {self.global_r2:.6f} | Global RMSE = {self.global_rmse:.4g} | "
            f"Median curve R² = {float(np.nanmedian(self.r2)):.6f} | "
            f"Iters = {self.n_iter} ({'converged' if self.converged else 'not converged'})"
        )
        return "\n".join(lines)


def fit_global(
    model: str | Model | Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    shared_params: list[str] | tuple[str, ...],
    p0: np.ndarray | None = None,
    bounds: tuple[Any, Any] | None = None,
    sigma: np.ndarray | None = None,
    loss: str = "linear",
    f_scale: float = 1.0,
    max_iter: int = 150,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    damping_init: float = 1e-3,
) -> GlobalFitResult:
    """Fit ``B`` curves jointly with a subset of parameters shared across all curves.

    Parameters
    ----------
    model : str, Model, or callable
        Model to fit.
    x : np.ndarray
        Shared 1D ``(N,)`` or per-curve 2D ``(B, N)`` coordinates.
    y : np.ndarray
        2D array of shape ``(B, N)``.
    shared_params : sequence of str
        Parameter names constrained to take a single shared value across all ``B`` curves.
    """
    mdl = get_model(model)
    y_2d = np.asarray(y, dtype=np.float64)
    if y_2d.ndim != 2:
        raise ValueError(f"fit_global expects 2D y of shape (B, N), got {y_2d.shape}.")
    b_size, n_pts = y_2d.shape

    x_arr = np.asarray(x, dtype=np.float64)
    x_2d = x_arr[None, :] if x_arr.ndim == 1 else x_arr

    all_names = list(mdl.param_names)
    shared_set = set(shared_params)
    unknown = shared_set - set(all_names)
    if unknown:
        raise ValueError(f"Unknown shared_params {sorted(unknown)}. Valid: {all_names}")
    shared_idx = [i for i, n in enumerate(all_names) if n in shared_set]
    local_idx = [i for i, n in enumerate(all_names) if n not in shared_set]
    n_shared = len(shared_idx)
    n_local = len(local_idx)

    # Build initial packed vector phi: [shared (n_shared), local_0..local_{B-1} (B * n_local)]
    p0_full = mdl.guess(x_2d, y_2d) if p0 is None else np.broadcast_to(np.asarray(p0, dtype=np.float64), (b_size, mdl.n_params)).copy()
    phi0_shared = np.nanmedian(p0_full[:, shared_idx], axis=0) if n_shared > 0 else np.empty(0)
    phi0_local = p0_full[:, local_idx].ravel() if n_local > 0 else np.empty(0)
    phi0 = np.concatenate([phi0_shared, phi0_local])

    def _unpack(phi_row: np.ndarray) -> np.ndarray:
        theta = np.empty((b_size, mdl.n_params), dtype=np.float64)
        if n_shared > 0:
            theta[:, shared_idx] = phi_row[:n_shared][None, :]
        if n_local > 0:
            theta[:, local_idx] = phi_row[n_shared:].reshape(b_size, n_local)
        return theta

    # Pack bounds if provided
    eff_bounds = bounds if bounds is not None else mdl.default_bounds()
    packed_bounds = None
    if eff_bounds is not None:
        lo_m = np.broadcast_to(np.asarray(eff_bounds[0], dtype=np.float64), (mdl.n_params,))
        hi_m = np.broadcast_to(np.asarray(eff_bounds[1], dtype=np.float64), (mdl.n_params,))
        lo_phi = np.concatenate([lo_m[shared_idx], np.tile(lo_m[local_idx], b_size)])
        hi_phi = np.concatenate([hi_m[shared_idx], np.tile(hi_m[local_idx], b_size)])
        packed_bounds = (lo_phi, hi_phi)

    def _global_eval(_dummy_x: np.ndarray, phi_batch: np.ndarray) -> np.ndarray:
        out = np.empty((phi_batch.shape[0], b_size * n_pts), dtype=np.float64)
        for row_i in range(phi_batch.shape[0]):
            theta = _unpack(phi_batch[row_i])
            out[row_i] = mdl.eval(x_2d, theta).ravel()
        return out

    sample_j = mdl.jacobian(x_2d[:1, :1], p0_full[:1])
    jac_fn = None
    if sample_j is not None:
        total_p = n_shared + b_size * n_local

        def _global_jac(_dummy_x: np.ndarray, phi_batch: np.ndarray) -> np.ndarray:
            j_out = np.zeros((phi_batch.shape[0], b_size * n_pts, total_p), dtype=np.float64)
            for row_i in range(phi_batch.shape[0]):
                theta = _unpack(phi_batch[row_i])
                j_blk = mdl.jacobian(x_2d, theta)  # (B, N, P)
                assert j_blk is not None
                if n_shared > 0:
                    j_out[row_i, :, :n_shared] = j_blk[:, :, shared_idx].reshape(b_size * n_pts, n_shared)
                if n_local > 0:
                    for b in range(b_size):
                        r0, r1 = b * n_pts, (b + 1) * n_pts
                        c0 = n_shared + b * n_local
                        j_out[row_i, r0:r1, c0 : c0 + n_local] = j_blk[b, :, local_idx].T
            return j_out

        jac_fn = _global_jac

    sig_flat = None
    if sigma is not None:
        sig_a = np.asarray(sigma, dtype=np.float64)
        sig_flat = np.broadcast_to(sig_a[None, :], (b_size, n_pts)).ravel() if sig_a.ndim == 1 else sig_a.ravel()

    raw = batched_lm(
        func=_global_eval,
        x=np.arange(b_size * n_pts, dtype=np.float64),
        y=y_2d.reshape(1, b_size * n_pts),
        p0=phi0,
        jac=jac_fn,
        bounds=packed_bounds,
        sigma=sig_flat,
        loss=loss,
        f_scale=f_scale,
        max_iter=max_iter,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        damping_init=damping_init,
    )

    params_unpacked = _unpack(raw.params[0])
    perr_unpacked = _unpack(raw.perr[0])
    y_hat = raw.y_hat[0].reshape(b_size, n_pts)
    residuals = raw.residuals[0].reshape(b_size, n_pts)

    rss_b = np.nansum(residuals * residuals, axis=1)
    rmse_b = np.sqrt(rss_b / max(n_pts, 1))
    y_mean = np.nanmean(y_2d, axis=1, keepdims=True)
    ss_tot_b = np.nansum((y_2d - y_mean) ** 2, axis=1)
    r2_b = np.where(ss_tot_b > 1e-30, 1.0 - rss_b / np.maximum(ss_tot_b, 1e-30), 1.0)

    return GlobalFitResult(
        model=mdl,
        shared_param_names=tuple(all_names[i] for i in shared_idx),
        local_param_names=tuple(all_names[i] for i in local_idx),
        params=params_unpacked,
        perr=perr_unpacked,
        y_hat=y_hat,
        residuals=residuals,
        r2=r2_b,
        rmse=rmse_b,
        global_r2=float(raw.r2[0]),
        global_rmse=float(raw.rmse[0]),
        n_iter=int(raw.n_iter[0]),
        converged=bool(raw.converged[0]),
    )
