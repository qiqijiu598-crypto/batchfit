"""2D surface fitting models and vectorized batch ``fit_surface`` API.

Supports both single 2D surfaces ``z = f(x, y)`` (scattered points or ``(H, W)``
grids) and batched 2D surfaces ``(B, H, W)`` or ``(B, M)`` (e.g. fitting
thousands of 2D Gaussian PSF / laser beam spots in parallel).
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from batchfit.backends import NumPyBackend, TorchBackend
from batchfit.models import _ALLOWED_AST_NODES, _SAFE_FUNCS, _safe_exp
from batchfit.solver import LMSolverResult, batched_lm


class SurfaceModel(ABC):
    """Base class for vectorized 2D surface models ``z = f(x, y; params)``."""

    name: str
    formula: str
    param_names: tuple[str, ...]

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @abstractmethod
    def eval(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Evaluate surface at ``x, y`` (shape ``(1, M)``) with ``params`` ``(B, P)`` -> ``(B, M)``."""

    def jacobian(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray | None:
        """Return analytical Jacobian of shape ``(B, M, P)``, or ``None`` for finite-diff."""
        return None

    def guess(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return vectorized initial parameter guess of shape ``(B, P)``."""
        return np.ones((z.shape[0], self.n_params), dtype=np.float64)

    def default_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        return None


class Plane2D(SurfaceModel):
    """2D plane: ``z = a * x + b * y + c``."""

    name = "plane2d"
    formula = "a * x + b * y + c"
    param_names = ("a", "b", "c")

    def eval(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        return params[:, 0:1] * x + params[:, 1:2] * y + params[:, 2:3]

    def jacobian(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        b = params.shape[0]
        xb = np.broadcast_to(x, (b, x.shape[1]))
        yb = np.broadcast_to(y, (b, y.shape[1]))
        return np.stack([xb, yb, np.ones_like(xb)], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        design = np.column_stack([x[0], y[0], np.ones_like(x[0])])  # (M, 3)
        if np.all(np.isfinite(z)):
            coeffs, *_ = np.linalg.lstsq(design, z.T, rcond=None)
            return coeffs.T.astype(np.float64)
        out = np.zeros((z.shape[0], 3), dtype=np.float64)
        out[:, 2] = np.nanmean(z, axis=1)
        return out


class Poly2D(SurfaceModel):
    """Quadratic 2D polynomial surface: ``c00 + c10*x + c01*y + c20*x^2 + c11*x*y + c02*y^2``."""

    name = "poly2d"
    formula = "c00 + c10*x + c01*y + c20*x^2 + c11*x*y + c02*y^2"
    param_names = ("c00", "c10", "c01", "c20", "c11", "c02")

    def eval(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        c00, c10, c01, c20, c11, c02 = (params[:, i : i + 1] for i in range(6))
        return c00 + c10 * x + c01 * y + c20 * x * x + c11 * x * y + c02 * y * y

    def jacobian(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        b = params.shape[0]
        xb = np.broadcast_to(x, (b, x.shape[1]))
        yb = np.broadcast_to(y, (b, y.shape[1]))
        return np.stack([np.ones_like(xb), xb, yb, xb * xb, xb * yb, yb * yb], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        xv, yv = x[0], y[0]
        design = np.column_stack([np.ones_like(xv), xv, yv, xv * xv, xv * yv, yv * yv])
        if np.all(np.isfinite(z)):
            coeffs, *_ = np.linalg.lstsq(design, z.T, rcond=None)
            return coeffs.T.astype(np.float64)
        out = np.zeros((z.shape[0], 6), dtype=np.float64)
        out[:, 0] = np.nanmean(z, axis=1)
        return out


class Gaussian2D(SurfaceModel):
    """2D elliptical Gaussian surface (PSF / beam spot):
    ``z = A * exp(-0.5 * ((x - x0)/sx)^2 - 0.5 * ((y - y0)/sy)^2) + c``.
    """

    name = "gaussian2d"
    formula = "A * exp(-0.5 * ((x - x0)/sx)^2 - 0.5 * ((y - y0)/sy)^2) + c"
    param_names = ("A", "x0", "y0", "sx", "sy", "c")

    def eval(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        x0 = params[:, 1:2]
        y0 = params[:, 2:3]
        sx = np.where(np.abs(params[:, 3:4]) > 1e-12, params[:, 3:4], 1e-12)
        sy = np.where(np.abs(params[:, 4:5]) > 1e-12, params[:, 4:5], 1e-12)
        c = params[:, 5:6]
        zx = (x - x0) / sx
        zy = (y - y0) / sy
        return amp * _safe_exp(-0.5 * (zx * zx + zy * zy)) + c

    def jacobian(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp = params[:, 0:1]
        x0 = params[:, 1:2]
        y0 = params[:, 2:3]
        sx = np.where(np.abs(params[:, 3:4]) > 1e-12, params[:, 3:4], 1e-12)
        sy = np.where(np.abs(params[:, 4:5]) > 1e-12, params[:, 4:5], 1e-12)
        zx = (x - x0) / sx
        zy = (y - y0) / sy
        e = _safe_exp(-0.5 * (zx * zx + zy * zy))
        dA = e
        dx0 = amp * e * (zx / sx)
        dy0 = amp * e * (zy / sy)
        dsx = amp * e * (zx * zx / sx)
        dsy = amp * e * (zy * zy / sy)
        dc = np.ones_like(e)
        return np.stack([dA, dx0, dy0, dsx, dsy, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        c = np.nanpercentile(z, 10, axis=1)
        z_adj = z - c[:, None]
        peak_idx = np.nanargmax(np.abs(z_adj), axis=1)
        rows = np.arange(z.shape[0])
        amp = z_adj[rows, peak_idx]
        x0 = x[0, peak_idx]
        y0 = y[0, peak_idx]

        # Estimate sx, sy from positive weighted second moments
        w = np.maximum(np.abs(z_adj), 0.0)
        w_sum = np.maximum(np.nansum(w, axis=1), 1e-12)
        var_x = np.nansum(w * (x - x0[:, None]) ** 2, axis=1) / w_sum
        var_y = np.nansum(w * (y - y0[:, None]) ** 2, axis=1) / w_sum
        x_span = float(np.nanmax(x) - np.nanmin(x))
        y_span = float(np.nanmax(y) - np.nanmin(y))
        sx = np.clip(np.sqrt(np.maximum(var_x, 1e-6)), x_span * 0.02 + 1e-6, x_span + 1e-6)
        sy = np.clip(np.sqrt(np.maximum(var_y, 1e-6)), y_span * 0.02 + 1e-6, y_span + 1e-6)
        return np.stack([amp, x0, y0, sx, sy, c], axis=-1)


class CustomSurfaceModel(SurfaceModel):
    """User-defined 2D surface model from a safe math expression in ``x`` and ``y``."""

    def __init__(
        self,
        func: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        param_names: tuple[str, ...] | list[str],
        name: str = "custom2d",
        formula: str = "custom2d(x, y, params)",
    ) -> None:
        self._func = func
        self.param_names = tuple(param_names)
        self.name = name
        self.formula = formula

    def eval(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        return np.asarray(self._func(x, y, params), dtype=np.float64)

    @classmethod
    def from_expression(
        cls,
        expr: str,
        param_names: list[str] | tuple[str, ...] | None = None,
        name: str = "custom2d",
    ) -> CustomSurfaceModel:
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
                n = node.id
                if n not in _SAFE_FUNCS and n not in ("x", "y"):
                    name_nodes.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), n))

        name_nodes.sort(key=lambda item: (item[0], item[1]))
        inferred: list[str] = []
        seen: set[str] = set()
        for _, _, n in name_nodes:
            if n not in seen:
                seen.add(n)
                inferred.append(n)

        p_names = tuple(param_names) if param_names is not None else tuple(inferred)
        if not p_names:
            raise ValueError(f"No parameters found in 2D expression {expr!r}.")
        code = compile(tree, "<batchfit-surface-expr>", "eval")

        def _eval(x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
            env: dict[str, Any] = dict(_SAFE_FUNCS)
            env["x"] = x
            env["y"] = y
            for idx, pname in enumerate(p_names):
                env[pname] = params[:, idx : idx + 1]
            out = eval(code, {"__builtins__": {}}, env)  # noqa: S307
            return np.broadcast_to(np.asarray(out, dtype=np.float64), (params.shape[0], x.shape[1])).copy()

        return cls(func=_eval, param_names=p_names, name=name, formula=expr.strip())


class RotatedGaussian2D(SurfaceModel):
    """Rotated 2D elliptical Gaussian (laser beams, astronomy PSF, microscopy)."""

    name = "gaussian2d_rot"
    formula = "A * exp(-0.5 * ((xr/sx)^2 + (yr/sy)^2)) + c  [rotated by theta]"
    param_names = ("A", "x0", "y0", "sx", "sy", "theta", "c")

    def eval(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, x0, y0, sx, sy, th, c = (params[:, i : i + 1] for i in range(7))
        sx = np.where(np.abs(sx) > 1e-12, sx, 1e-12)
        sy = np.where(np.abs(sy) > 1e-12, sy, 1e-12)
        dx = x - x0
        dy = y - y0
        ct, st = np.cos(th), np.sin(th)
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        return amp * _safe_exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)) + c

    def jacobian(self, x: np.ndarray, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        amp, x0, y0, sx, sy, th = (params[:, i : i + 1] for i in range(6))
        sx = np.where(np.abs(sx) > 1e-12, sx, 1e-12)
        sy = np.where(np.abs(sy) > 1e-12, sy, 1e-12)
        dx = x - x0
        dy = y - y0
        ct, st = np.cos(th), np.sin(th)
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        zx = xr / sx
        zy = yr / sy
        e = _safe_exp(-0.5 * (zx * zx + zy * zy))

        dA = e
        dx0 = amp * e * (zx * ct / sx - zy * st / sy)
        dy0 = amp * e * (zx * st / sx + zy * ct / sy)
        dsx = amp * e * (zx * zx / sx)
        dsy = amp * e * (zy * zy / sy)
        dth = amp * e * (-zx * yr / sx + zy * xr / sy)
        dc = np.ones_like(e)
        return np.stack([dA, dx0, dy0, dsx, dsy, dth, dc], axis=-1)

    def guess(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        g = Gaussian2D().guess(x, y, z)  # A, x0, y0, sx, sy, c
        th = np.zeros((z.shape[0], 1), dtype=np.float64)
        return np.concatenate([g[:, :5], th, g[:, 5:6]], axis=1)


SURFACE_REGISTRY: dict[str, Callable[[], SurfaceModel]] = {
    "plane2d": Plane2D,
    "plane": Plane2D,
    "poly2d": Poly2D,
    "gaussian2d": Gaussian2D,
    "gauss2d": Gaussian2D,
    "gaussian2d_rot": RotatedGaussian2D,
    "gauss2d_rot": RotatedGaussian2D,
}


def list_surface_models() -> list[str]:
    """Return canonical names of all built-in 2D surface models."""
    return ["plane2d", "poly2d", "gaussian2d", "gaussian2d_rot"]


def get_surface_model(model: str | SurfaceModel) -> SurfaceModel:
    """Resolve a 2D surface model name, expression string, or SurfaceModel instance."""
    if isinstance(model, SurfaceModel):
        return model
    if isinstance(model, str):
        key = model.strip().lower()
        if key in SURFACE_REGISTRY:
            return SURFACE_REGISTRY[key]()
        return CustomSurfaceModel.from_expression(model)
    raise TypeError(f"Unsupported surface model type: {type(model).__name__}")


@dataclass
class SurfaceFitResult:
    """Result object returned by :func:`batchfit.fit_surface`."""

    model: SurfaceModel
    is_batch: bool
    grid_shape: tuple[int, ...]
    _raw: LMSolverResult
    backend: str = "numpy"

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
    def z_hat(self) -> np.ndarray:
        out = self._raw.y_hat.reshape((self.batch_size, *self.grid_shape))
        return out if self.is_batch else out[0]

    @property
    def residuals(self) -> np.ndarray:
        out = self._raw.residuals.reshape((self.batch_size, *self.grid_shape))
        return out if self.is_batch else out[0]

    @property
    def r2(self) -> np.ndarray | float:
        return self._raw.r2 if self.is_batch else float(self._raw.r2[0])

    @property
    def adj_r2(self) -> np.ndarray | float:
        return self._raw.adj_r2 if self.is_batch else float(self._raw.adj_r2[0])

    @property
    def rmse(self) -> np.ndarray | float:
        return self._raw.rmse if self.is_batch else float(self._raw.rmse[0])

    @property
    def converged(self) -> np.ndarray | bool:
        return self._raw.converged if self.is_batch else bool(self._raw.converged[0])

    def predict(self, x_new: np.ndarray, y_new: np.ndarray) -> np.ndarray:
        """Evaluate the fitted 2D surface on new ``(x_new, y_new)`` coordinates."""
        xa = np.asarray(x_new, dtype=np.float64)
        ya = np.asarray(y_new, dtype=np.float64)
        out_shape = xa.shape
        pred = self.model.eval(xa.ravel()[None, :], ya.ravel()[None, :], self._raw.params)
        pred = pred.reshape((self.batch_size, *out_shape))
        return pred if self.is_batch else pred[0]

    def summary(self, index: int = 0) -> str:
        idx = 0 if not self.is_batch else int(index)
        lines = [
            f"batchfit 2D Surface Result — Model: {self.model.name} ({self.model.formula})",
            "-" * 68,
        ]
        if self.is_batch:
            conv_rate = 100.0 * float(np.mean(self._raw.converged))
            lines.append(
                f"Batch size: {self.batch_size} | Converged: {conv_rate:.1f}% | "
                f"Median R²: {float(np.nanmedian(self._raw.r2)):.6f}"
            )
            lines.append(f"Showing surface #{idx}:")
            lines.append("-" * 68)
        lines.append(f"{'Param':<12} {'Value':>14} {'± Std Err':>14}")
        for j, name in enumerate(self.param_names):
            lines.append(f"{name:<12} {self._raw.params[idx, j]:>14.6g} {self._raw.perr[idx, j]:>14.4g}")
        lines.append("-" * 68)
        lines.append(
            f"R² = {self._raw.r2[idx]:.6f} | RMSE = {self._raw.rmse[idx]:.4g} | "
            f"Iters = {int(self._raw.n_iter[idx])}"
        )
        return "\n".join(lines)


def fit_surface(
    model: str | SurfaceModel,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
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
) -> SurfaceFitResult:
    """Fit a 2D surface model ``z = f(x, y)`` to a single surface or batch of surfaces.

    Accepted shapes:
    - Scattered points: ``x (M,), y (M,), z (M,)`` (single) or ``z (B, M)`` (batch)
    - Meshgrid: ``x (H, W), y (H, W), z (H, W)`` (single) or ``z (B, H, W)`` (batch)
    """
    mdl = get_surface_model(model)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)

    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x shape {x_arr.shape} must match y shape {y_arr.shape}.")

    grid_shape = x_arr.shape
    n_pts = int(x_arr.size)

    if z_arr.shape == grid_shape:
        is_batch = False
        z_2d = z_arr.reshape(1, n_pts)
    elif z_arr.ndim == len(grid_shape) + 1 and z_arr.shape[1:] == grid_shape:
        is_batch = True
        z_2d = z_arr.reshape(z_arr.shape[0], n_pts)
    else:
        raise ValueError(
            f"z shape {z_arr.shape} is incompatible with coordinate shape {grid_shape}."
        )

    x_flat = x_arr.reshape(1, n_pts)
    y_flat = y_arr.reshape(1, n_pts)

    sig_flat = None
    if sigma is not None:
        sig_arr = np.asarray(sigma, dtype=np.float64)
        if sig_arr.shape == grid_shape:
            sig_flat = sig_arr.reshape(n_pts)
        elif sig_arr.shape == z_arr.shape:
            sig_flat = sig_arr.reshape(z_2d.shape)
        else:
            raise ValueError(f"sigma shape {sig_arr.shape} does not match z shape {z_arr.shape}.")

    p0_arr = mdl.guess(x_flat, y_flat, z_2d) if p0 is None else np.asarray(p0, dtype=np.float64)
    eff_bounds = bounds if bounds is not None else mdl.default_bounds()

    # Bind (x_flat, y_flat) into 1D-compatible adapter for batched_lm
    def _eval_adapter(_dummy_x: np.ndarray, params: np.ndarray) -> np.ndarray:
        return mdl.eval(x_flat, y_flat, params)

    sample_j = mdl.jacobian(x_flat[:, :1], y_flat[:, :1], p0_arr[:1] if p0_arr.ndim == 2 else p0_arr[None, :])
    jac_adapter = (
        (lambda _dummy_x, params: mdl.jacobian(x_flat, y_flat, params))
        if sample_j is not None
        else None
    )

    dummy_x = np.arange(n_pts, dtype=np.float64)
    raw = batched_lm(
        func=_eval_adapter,
        x=dummy_x,
        y=z_2d,
        p0=p0_arr,
        jac=jac_adapter,
        bounds=eff_bounds,
        sigma=sig_flat,
        absolute_sigma=absolute_sigma,
        max_iter=max_iter,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        damping_init=damping_init,
        backend=backend,
    )

    backend_name = backend if isinstance(backend, str) else backend.name
    return SurfaceFitResult(
        model=mdl,
        is_batch=is_batch,
        grid_shape=grid_shape,
        _raw=raw,
        backend=backend_name,
    )
