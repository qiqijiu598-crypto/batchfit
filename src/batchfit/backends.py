"""Compute backend abstraction for batchfit.

Provides a lightweight pure-NumPy backend by default, plus an optional
PyTorch backend (CPU/CUDA) when ``torch`` is installed.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Backend(Protocol):
    """Minimal array/linear-algebra interface for batched LM."""

    name: str

    def asarray(self, x: Any, dtype: Any = None) -> Any: ...
    def to_numpy(self, x: Any) -> np.ndarray: ...
    def batched_solve(self, a: Any, b: Any) -> Any: ...


class NumPyBackend:
    """Default pure-NumPy vectorized backend."""

    name = "numpy"

    def asarray(self, x: Any, dtype: Any = np.float64) -> np.ndarray:
        return np.asarray(x, dtype=dtype)

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def batched_solve(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Solve ``A @ x = b`` for a batch of linear systems safely.

        Falls back to Tikhonov-regularized least squares for any singular
        curve in the batch so a single ill-conditioned curve never aborts
        a large batch.
        """
        try:
            return np.linalg.solve(a, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            batch_size, n_params = b.shape
            out = np.zeros_like(b)
            eye = np.eye(n_params, dtype=a.dtype)
            for i in range(batch_size):
                try:
                    out[i] = np.linalg.solve(a[i], b[i])
                except np.linalg.LinAlgError:
                    # Add tiny ridge and fall back to lstsq
                    reg = a[i] + 1e-8 * eye
                    sol, *_ = np.linalg.lstsq(reg, b[i], rcond=None)
                    out[i] = sol
            return out

    def batched_pinv(self, a: np.ndarray) -> np.ndarray:
        """Safely invert a batch of square matrices, falling back to pinv."""
        try:
            return np.linalg.inv(a)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(a)


class TorchBackend:
    """Optional PyTorch backend for CPU or CUDA batched linear solves.

    Requires ``pip install batchfit[torch]``.
    """

    def __init__(self, device: str = "auto") -> None:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PyTorch backend requested, but 'torch' is not installed. "
                "Install it with: pip install batchfit[torch]"
            ) from exc

        self._torch = torch
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.name = f"torch:{self.device}"

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        torch = self._torch
        dt = torch.float64 if dtype is None else dtype
        return torch.as_tensor(x, dtype=dt, device=self.device)

    def to_numpy(self, x: Any) -> np.ndarray:
        if isinstance(x, np.ndarray):
            return x.astype(np.float64, copy=False)
        return x.detach().cpu().numpy().astype(np.float64, copy=False)

    def batched_solve(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        torch = self._torch
        a_t = self.asarray(a)
        b_t = self.asarray(b).unsqueeze(-1)
        sol, info = torch.linalg.solve_ex(a_t, b_t)
        if torch.any(info != 0):
            bad = info != 0
            p = a_t.shape[-1]
            eye = torch.eye(p, dtype=a_t.dtype, device=self.device)
            sol_bad = torch.linalg.lstsq(a_t[bad] + 1e-8 * eye, b_t[bad]).solution
            sol[bad] = sol_bad
        return self.to_numpy(sol.squeeze(-1))

    def batched_pinv(self, a: np.ndarray) -> np.ndarray:
        torch = self._torch
        a_t = self.asarray(a)
        inv_t, info = torch.linalg.inv_ex(a_t)
        if torch.any(info != 0):
            bad = info != 0
            inv_t[bad] = torch.linalg.pinv(a_t[bad])
        return self.to_numpy(inv_t)


def get_backend(name: str = "numpy") -> NumPyBackend | TorchBackend:
    """Resolve a backend by name ('numpy', 'torch', 'cuda', 'torch:cpu', etc.)."""
    key = name.lower().strip()
    if key in ("numpy", "np", "cpu"):
        return NumPyBackend()
    if key == "torch":
        return TorchBackend(device="auto")
    if key == "cuda":
        return TorchBackend(device="cuda")
    if key.startswith("torch:"):
        return TorchBackend(device=key.split(":", 1)[1])
    raise ValueError(
        f"Unknown backend {name!r}. Supported backends: 'numpy', 'torch', 'cuda'."
    )
