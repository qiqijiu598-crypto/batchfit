"""Vectorized batched Levenberg-Marquardt nonlinear least-squares solver.

Solves ``B`` independent nonlinear least-squares problems in parallel:

    min_{theta_b}  0.5 * sum_{i=1}^N w_{b,i} * (f(x_{b,i}, theta_b) - y_{b,i})^2

subject to optional box bounds ``lower <= theta_b <= upper``.

Key features:
- Per-curve adaptive Nielsen damping (converged curves freeze immediately while
  remaining curves continue iterating).
- Analytical Jacobian support + vectorized central finite-difference fallback.
- Safe batched linear solves with Tikhonov fallback so one pathological curve
  never crashes a batch of thousands.
- Full statistical diagnostics: covariance matrix, 1-sigma errors, 95% CI,
  R^2, adjusted R^2, RMSE, MAE, AIC, BIC.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from batchfit.backends import NumPyBackend, TorchBackend, get_backend

ModelFunc = Callable[[np.ndarray, np.ndarray], np.ndarray]
JacobianFunc = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class LMSolverResult:
    """Low-level output of :func:`batched_lm`."""

    params: np.ndarray          # (B, P)
    pcov: np.ndarray            # (B, P, P)
    perr: np.ndarray            # (B, P)
    ci95: np.ndarray            # (B, P, 2)
    residuals: np.ndarray       # (B, N)  y - y_hat
    y_hat: np.ndarray           # (B, N)
    rss: np.ndarray             # (B,)    unweighted sum of squared residuals
    weighted_rss: np.ndarray    # (B,)    weighted sum of squared residuals
    rmse: np.ndarray            # (B,)
    mae: np.ndarray             # (B,)
    r2: np.ndarray              # (B,)
    adj_r2: np.ndarray          # (B,)
    aic: np.ndarray             # (B,)
    bic: np.ndarray             # (B,)
    n_iter: np.ndarray          # (B,)    int
    converged: np.ndarray       # (B,)    bool
    status: np.ndarray          # (B,)    int (1=ftol, 2=xtol, 3=gtol, 0=max_iter, -1=stalled)


def _numerical_jacobian(
    func: ModelFunc,
    x: np.ndarray,
    params: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Vectorized central finite-difference Jacobian of shape ``(B, N, P)``."""
    batch_size, n_params = params.shape
    n_points = x.shape[1]
    jac = np.empty((batch_size, n_points, n_params), dtype=np.float64)

    for j in range(n_params):
        step = eps * np.maximum(np.abs(params[:, j]), 1.0)
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[:, j] = params[:, j] + step
        p_minus[:, j] = params[:, j] - step

        if lower is not None:
            p_minus[:, j] = np.maximum(p_minus[:, j], lower[j])
        if upper is not None:
            p_plus[:, j] = np.minimum(p_plus[:, j], upper[j])

        denom = p_plus[:, j] - p_minus[:, j]
        # Guard against zero-width step (e.g. fixed parameter where lower == upper)
        safe_denom = np.where(np.abs(denom) > 1e-15, denom, 1.0)
        f_plus = func(x, p_plus)
        f_minus = func(x, p_minus)
        jac[:, :, j] = np.where(
            (np.abs(denom) > 1e-15)[:, None],
            (f_plus - f_minus) / safe_denom[:, None],
            0.0,
        )

    return jac


def _prepare_bounds(
    bounds: tuple[np.ndarray | float, np.ndarray | float] | None,
    n_params: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize bounds into ``(lower, upper)`` float64 arrays of shape ``(P,)``."""
    if bounds is None:
        return (
            np.full(n_params, -np.inf, dtype=np.float64),
            np.full(n_params, np.inf, dtype=np.float64),
        )
    low, high = bounds
    lower = np.broadcast_to(np.asarray(low, dtype=np.float64), (n_params,)).copy()
    upper = np.broadcast_to(np.asarray(high, dtype=np.float64), (n_params,)).copy()
    if np.any(lower > upper):
        raise ValueError("Each lower bound must be <= the corresponding upper bound.")
    return lower, upper


def _prepare_weights(
    y: np.ndarray,
    sigma: np.ndarray | None,
) -> np.ndarray:
    """Convert optional 1-sigma uncertainties into weights ``w = 1 / sigma^2``."""
    if sigma is None:
        return np.ones_like(y, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    if sig.ndim == 1:
        sig = np.broadcast_to(sig[None, :], y.shape)
    elif sig.shape != y.shape:
        raise ValueError(f"sigma shape {sig.shape} does not match y shape {y.shape}.")
    if np.any(sig <= 0):
        raise ValueError("sigma values must be strictly positive.")
    return 1.0 / (sig * sig)


def _robust_loss(
    w_r2: np.ndarray,
    loss: str,
    f_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute robust loss rho(z) * f_scale^2 and IRLS weight multiplier rho'(z).

    ``w_r2`` is ``weights * r^2`` of shape ``(B, N)``.
    """
    if loss == "linear":
        return w_r2, np.ones_like(w_r2)
    fs2 = f_scale * f_scale
    z = w_r2 / fs2
    if loss == "soft_l1":
        sq = np.sqrt(1.0 + z)
        return 2.0 * (sq - 1.0) * fs2, 1.0 / sq
    if loss == "huber":
        mask = z <= 1.0
        sq = np.sqrt(np.maximum(z, 1.0))
        rho = np.where(mask, z, 2.0 * sq - 1.0) * fs2
        rho_d = np.where(mask, 1.0, 1.0 / sq)
        return rho, rho_d
    if loss == "cauchy":
        return np.log1p(z) * fs2, 1.0 / (1.0 + z)
    raise ValueError(
        f"Unknown loss {loss!r}. Supported losses: 'linear', 'soft_l1', 'huber', 'cauchy'."
    )


def batched_lm(
    func: ModelFunc,
    x: np.ndarray,
    y: np.ndarray,
    p0: np.ndarray,
    jac: JacobianFunc | None = None,
    bounds: tuple[np.ndarray | float, np.ndarray | float] | None = None,
    sigma: np.ndarray | None = None,
    absolute_sigma: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    max_iter: int = 100,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    damping_init: float = 1e-3,
    fd_eps: float = 1e-6,
    backend: str | NumPyBackend | TorchBackend = "numpy",
    chunk_size: int | None = 256,
) -> LMSolverResult:
    """Run vectorized batched Levenberg-Marquardt nonlinear least squares.

    Parameters
    ----------
    func : callable
        Vectorized model function ``f(x, params) -> y_hat``.
        ``x`` has shape ``(B_active, N)`` (or ``(1, N)`` when shared) and
        ``params`` has shape ``(B_active, P)``. Must return shape ``(B_active, N)``.
    x : np.ndarray
        Independent variable of shape ``(N,)`` (shared across batch) or ``(B, N)``.
    y : np.ndarray
        Observed data of shape ``(B, N)``.
    p0 : np.ndarray
        Initial parameter guesses of shape ``(P,)`` or ``(B, P)``.
    jac : callable, optional
        Analytical Jacobian ``jac(x, params) -> (B_active, N, P)``. If ``None``,
        vectorized central finite differences are used.
    bounds : tuple of (lower, upper), optional
        Box constraints on parameters, each scalar or shape ``(P,)``.
    sigma : np.ndarray, optional
        1-sigma uncertainties of shape ``(N,)`` or ``(B, N)``.
    absolute_sigma : bool, default=False
        If ``True``, parameter covariance is not scaled by reduced chi-squared.
    max_iter : int, default=100
        Maximum number of LM iterations.
    ftol, xtol, gtol : float, default=1e-8
        Relative cost, parameter step, and gradient termination tolerances.
    damping_init : float, default=1e-3
        Initial Marquardt damping factor.
    fd_eps : float, default=1e-6
        Relative step size for finite-difference Jacobian.
    backend : str or Backend, default="numpy"
        Compute backend (``"numpy"``, ``"torch"``, ``"cuda"``).

    Returns
    -------
    LMSolverResult
        Fitted parameters, covariance, uncertainties, and goodness-of-fit metrics.
    """
    be = get_backend(backend) if isinstance(backend, str) else backend

    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 2:
        raise ValueError(f"batched_lm expects 2D y of shape (B, N), got shape {y_arr.shape}.")
    batch_size, n_points = y_arr.shape

    # Process large CPU batches in L2-cache-friendly chunks for higher throughput and lower peak RAM
    if (
        chunk_size is not None
        and chunk_size > 0
        and batch_size > chunk_size
        and be.name == "numpy"
    ):
        x_in = np.asarray(x, dtype=np.float64)
        p0_in = np.asarray(p0, dtype=np.float64)
        sig_in = None if sigma is None else np.asarray(sigma, dtype=np.float64)
        parts: list[LMSolverResult] = []
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            x_c = x_in if x_in.ndim == 1 else x_in[start:end]
            p0_c = p0_in if p0_in.ndim == 1 else p0_in[start:end]
            sig_c = None if sig_in is None else (sig_in if sig_in.ndim == 1 else sig_in[start:end])
            parts.append(
                batched_lm(
                    func=func,
                    x=x_c,
                    y=y_arr[start:end],
                    p0=p0_c,
                    jac=jac,
                    bounds=bounds,
                    sigma=sig_c,
                    absolute_sigma=absolute_sigma,
                    loss=loss,
                    f_scale=f_scale,
                    max_iter=max_iter,
                    ftol=ftol,
                    xtol=xtol,
                    gtol=gtol,
                    damping_init=damping_init,
                    fd_eps=fd_eps,
                    backend=be,
                    chunk_size=None,
                )
            )
        return LMSolverResult(
            params=np.concatenate([r.params for r in parts], axis=0),
            pcov=np.concatenate([r.pcov for r in parts], axis=0),
            perr=np.concatenate([r.perr for r in parts], axis=0),
            ci95=np.concatenate([r.ci95 for r in parts], axis=0),
            residuals=np.concatenate([r.residuals for r in parts], axis=0),
            y_hat=np.concatenate([r.y_hat for r in parts], axis=0),
            rss=np.concatenate([r.rss for r in parts], axis=0),
            weighted_rss=np.concatenate([r.weighted_rss for r in parts], axis=0),
            rmse=np.concatenate([r.rmse for r in parts], axis=0),
            mae=np.concatenate([r.mae for r in parts], axis=0),
            r2=np.concatenate([r.r2 for r in parts], axis=0),
            adj_r2=np.concatenate([r.adj_r2 for r in parts], axis=0),
            aic=np.concatenate([r.aic for r in parts], axis=0),
            bic=np.concatenate([r.bic for r in parts], axis=0),
            n_iter=np.concatenate([r.n_iter for r in parts], axis=0),
            converged=np.concatenate([r.converged for r in parts], axis=0),
            status=np.concatenate([r.status for r in parts], axis=0),
        )

    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        if x_arr.shape[0] != n_points:
            raise ValueError(f"x length {x_arr.shape[0]} != y columns {n_points}.")
        x_shared = True
        x_2d = x_arr[None, :]  # (1, N) broadcasts across active batches
    elif x_arr.ndim == 2:
        if x_arr.shape != (batch_size, n_points):
            raise ValueError(f"x shape {x_arr.shape} does not match y shape {y_arr.shape}.")
        x_shared = False
        x_2d = x_arr
    else:
        raise ValueError(f"x must be 1D or 2D, got shape {x_arr.shape}.")

    p0_arr = np.asarray(p0, dtype=np.float64)
    if p0_arr.ndim == 1:
        params = np.broadcast_to(p0_arr[None, :], (batch_size, p0_arr.shape[0])).copy()
    elif p0_arr.ndim == 2 and p0_arr.shape[0] == batch_size:
        params = p0_arr.copy()
    else:
        raise ValueError(
            f"p0 must have shape (P,) or ({batch_size}, P), got {p0_arr.shape}."
        )
    n_params = params.shape[1]

    lower, upper = _prepare_bounds(bounds, n_params)
    has_bounds = bool(np.any(np.isfinite(lower)) or np.any(np.isfinite(upper)))
    if has_bounds:
        params = np.clip(params, lower, upper)

    weights = _prepare_weights(y_arr, sigma)

    # Handle NaN/Inf points cleanly by zeroing their weight
    valid_mask = np.isfinite(y_arr) & np.isfinite(x_2d if not x_shared else np.broadcast_to(x_2d, y_arr.shape))
    weights = np.where(valid_mask, weights, 0.0)
    y_clean = np.where(valid_mask, y_arr, 0.0)
    if not x_shared:
        x_2d = np.where(valid_mask, x_2d, 0.0)
    else:
        x_2d = np.where(np.isfinite(x_2d), x_2d, 0.0)

    def _eval_jac(x_sub: np.ndarray, p_sub: np.ndarray) -> np.ndarray:
        if jac is not None:
            return np.asarray(jac(x_sub, p_sub), dtype=np.float64)
        return _numerical_jacobian(
            func,
            x_sub,
            p_sub,
            lower=lower if has_bounds else None,
            upper=upper if has_bounds else None,
            eps=fd_eps,
        )

    # Initial evaluation
    y_hat = np.asarray(func(x_2d, params), dtype=np.float64)
    y_hat = np.where(valid_mask, y_hat, 0.0)
    res = y_hat - y_clean  # (B, N)
    loss_key = loss.lower().strip()
    if f_scale <= 0:
        raise ValueError("f_scale must be strictly positive.")
    rho_val, irls_mult = _robust_loss(weights * res * res, loss_key, f_scale)
    cost = 0.5 * np.sum(rho_val, axis=1)  # (B,)

    lam = np.full(batch_size, float(damping_init), dtype=np.float64)
    nu = np.full(batch_size, 2.0, dtype=np.float64)
    active = np.ones(batch_size, dtype=bool)
    n_iter = np.zeros(batch_size, dtype=np.int32)
    status = np.zeros(batch_size, dtype=np.int32)

    # Cache Jacobian & normal equations per curve so rejected steps don't recompute J
    need_jac = np.ones(batch_size, dtype=bool)
    H_all = np.zeros((batch_size, n_params, n_params), dtype=np.float64)
    g_all = np.zeros((batch_size, n_params), dtype=np.float64)
    diag_idx = np.arange(n_params)

    for _it in range(max_iter):
        active_idx = np.flatnonzero(active)
        if active_idx.size == 0:
            break

        # Recompute Jacobian only for active curves whose parameters changed
        recompute_mask = need_jac[active_idx]
        if np.any(recompute_mask):
            rec_idx = active_idx[recompute_mask]
            x_rec = x_2d if x_shared else x_2d[rec_idx]
            J_rec = _eval_jac(x_rec, params[rec_idx])  # (B_rec, N, P)
            J_rec = np.where(valid_mask[rec_idx, :, None], J_rec, 0.0)
            eff_w = weights[rec_idx] * irls_mult[rec_idx]
            Jw = J_rec * eff_w[:, :, None]
            Jw_T = Jw.swapaxes(1, 2)  # (B_rec, P, N)
            H_all[rec_idx] = Jw_T @ J_rec
            g_all[rec_idx] = (Jw_T @ res[rec_idx, :, None]).squeeze(-1)
            need_jac[rec_idx] = False

        # Check projected gradient convergence before taking a step
        g_act = g_all[active_idx]
        if has_bounds:
            p_act = params[active_idx]
            at_low = (p_act <= lower + 1e-12) & (g_act > 0.0)
            at_high = (p_act >= upper - 1e-12) & (g_act < 0.0)
            g_proj = np.where(at_low | at_high, 0.0, g_act)
            g_inf = np.max(np.abs(g_proj), axis=1)
        else:
            g_inf = np.max(np.abs(g_act), axis=1)

        g_conv = g_inf <= gtol
        if np.any(g_conv):
            done_g = active_idx[g_conv]
            active[done_g] = False
            status[done_g] = 3
            active_idx = active_idx[~g_conv]
            if active_idx.size == 0:
                break

        n_iter[active_idx] += 1

        H_act = H_all[active_idx]
        g_act = g_all[active_idx]
        lam_act = lam[active_idx]

        # Build damped normal matrix: H + lambda * diag(max(diag(H), 1e-8))
        A = H_act.copy()
        diag_H = np.diagonal(H_act, axis1=1, axis2=2)
        scale = np.maximum(diag_H, 1e-8)
        A[:, diag_idx, diag_idx] += lam_act[:, None] * scale

        delta = be.batched_solve(A, -g_act)

        p_act = params[active_idx]
        p_trial = p_act + delta
        if has_bounds:
            p_trial = np.clip(p_trial, lower, upper)
        step_eff = p_trial - p_act

        x_act = x_2d if x_shared else x_2d[active_idx]
        y_trial = np.asarray(func(x_act, p_trial), dtype=np.float64)
        y_trial = np.where(valid_mask[active_idx], y_trial, 0.0)
        res_trial = y_trial - y_clean[active_idx]
        rho_trial, irls_trial = _robust_loss(
            weights[active_idx] * res_trial * res_trial, loss_key, f_scale
        )
        cost_trial = 0.5 * np.sum(rho_trial, axis=1)

        cost_act = cost[active_idx]
        d_cost = cost_act - cost_trial
        finite_trial = np.isfinite(cost_trial)
        accepted = finite_trial & (cost_trial < cost_act)

        # Predicted reduction: -step^T g - 0.5 * step^T H step
        H_step = (H_act @ step_eff[:, :, None]).squeeze(-1)
        pred = -np.sum(step_eff * g_act, axis=1) - 0.5 * np.sum(step_eff * H_step, axis=1)
        rho = np.where(pred > 1e-18, d_cost / np.maximum(pred, 1e-18), 0.0)

        if np.any(accepted):
            acc_local = np.flatnonzero(accepted)
            acc_global = active_idx[acc_local]

            params[acc_global] = p_trial[acc_local]
            y_hat[acc_global] = y_trial[acc_local]
            res[acc_global] = res_trial[acc_local]
            cost[acc_global] = cost_trial[acc_local]
            irls_mult[acc_global] = irls_trial[acc_local]
            need_jac[acc_global] = True

            # Nielsen smooth damping decrease
            factor = np.maximum(1.0 / 3.0, 1.0 - (2.0 * rho[acc_local] - 1.0) ** 3)
            lam[acc_global] = np.clip(lam[acc_global] * factor, 1e-12, 1e12)
            nu[acc_global] = 2.0

            # Check ftol and xtol convergence on accepted steps
            f_conv = np.abs(d_cost[acc_local]) <= ftol * (cost_act[acc_local] + 1e-12)
            step_norm = np.linalg.norm(step_eff[acc_local], axis=1)
            param_norm = np.linalg.norm(p_trial[acc_local], axis=1)
            x_conv = step_norm <= xtol * (param_norm + xtol)

            done_f = acc_global[f_conv]
            done_x = acc_global[(~f_conv) & x_conv]
            if done_f.size > 0:
                active[done_f] = False
                status[done_f] = 1
            if done_x.size > 0:
                active[done_x] = False
                status[done_x] = 2

        rejected = ~accepted
        if np.any(rejected):
            rej_local = np.flatnonzero(rejected)
            rej_global = active_idx[rej_local]

            lam[rej_global] = np.minimum(lam[rej_global] * nu[rej_global], 1e12)
            nu[rej_global] = np.minimum(nu[rej_global] * 2.0, 1e12)

            # Stop if damping saturated or effective step vanished
            step_norm_rej = np.linalg.norm(step_eff[rej_local], axis=1)
            param_norm_rej = np.linalg.norm(p_act[rej_local], axis=1)
            stalled = (lam[rej_global] >= 1e11) | (step_norm_rej <= 1e-14 * (param_norm_rej + 1e-14))
            if np.any(stalled):
                done_s = rej_global[stalled]
                active[done_s] = False
                status[done_s] = np.where(
                    step_norm_rej[stalled] <= xtol * (param_norm_rej[stalled] + xtol),
                    2,
                    -1,
                )

    # Final Jacobian and covariance estimation
    J_final = _eval_jac(x_2d, params)
    J_final = np.where(valid_mask[:, :, None], J_final, 0.0)
    Jw_final = J_final * weights[:, :, None]
    H_final = Jw_final.swapaxes(1, 2) @ J_final
    H_inv = be.batched_pinv(H_final)

    residuals = np.where(valid_mask, y_clean - y_hat, np.nan)
    n_valid = np.sum(valid_mask, axis=1)
    rss = np.nansum(residuals * residuals, axis=1)
    weighted_rss = np.sum(weights * (y_hat - y_clean) ** 2, axis=1)
    dof = np.maximum(n_valid - n_params, 1)

    if absolute_sigma:
        pcov = H_inv
    else:
        s2 = weighted_rss / dof
        pcov = H_inv * s2[:, None, None]

    diag_cov = np.diagonal(pcov, axis1=1, axis2=2)
    perr = np.sqrt(np.maximum(diag_cov, 0.0))
    # 95% confidence interval (normal approx 1.959964; accurate for N - P >= 30, standard fast fallback)
    z95 = 1.959963984540054
    ci95 = np.stack([params - z95 * perr, params + z95 * perr], axis=-1)

    # Goodness-of-fit statistics
    safe_n = np.maximum(n_valid, 1)
    rmse = np.sqrt(rss / safe_n)
    mae = np.nansum(np.abs(residuals), axis=1) / safe_n

    y_mean = np.sum(np.where(valid_mask, y_clean, 0.0), axis=1) / safe_n
    ss_tot = np.sum(np.where(valid_mask, (y_clean - y_mean[:, None]) ** 2, 0.0), axis=1)
    r2 = np.where(ss_tot > 1e-30, 1.0 - rss / np.maximum(ss_tot, 1e-30), np.where(rss <= 1e-30, 1.0, 0.0))
    denom_adj = np.maximum(n_valid - n_params - 1, 1)
    adj_r2 = 1.0 - (1.0 - r2) * np.maximum(n_valid - 1, 1) / denom_adj

    mse_safe = np.maximum(rss / safe_n, 1e-300)
    aic = safe_n * np.log(mse_safe) + 2.0 * n_params
    bic = safe_n * np.log(mse_safe) + n_params * np.log(safe_n)

    converged = status > 0

    return LMSolverResult(
        params=params,
        pcov=pcov,
        perr=perr,
        ci95=ci95,
        residuals=residuals,
        y_hat=y_hat,
        rss=rss,
        weighted_rss=weighted_rss,
        rmse=rmse,
        mae=mae,
        r2=r2,
        adj_r2=adj_r2,
        aic=aic,
        bic=bic,
        n_iter=n_iter,
        converged=converged,
        status=status,
    )
