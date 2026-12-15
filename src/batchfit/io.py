"""Data I/O and scientific preprocessing utilities for batchfit.

Provides:
- ``load_csv``: load 1D or multi-column batch curves from CSV/TSV files.
- ``save_results``: export ``BatchFitResult`` / ``SurfaceFitResult`` to CSV or JSON.
- ``select_roi``: restrict data to an ``[x_min, x_max]`` region of interest.
- ``baseline_als``: vectorized Asymmetric Least Squares (Eilers & Boelens 2005)
  baseline estimation for Raman / XRD / FTIR spectroscopy.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_csv(
    path: str | Path,
    delimiter: str = ",",
    skip_header: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(x, y)`` from a numeric CSV/TSV file.

    Column 0 is treated as ``x`` of shape ``(N,)``.
    - If there are 2 columns, returns 1D ``y`` of shape ``(N,)``.
    - If there are ``1 + B`` columns (``B > 1``), returns 2D ``y`` of shape ``(B, N)``.
    """
    arr = np.loadtxt(Path(path), delimiter=delimiter, skiprows=skip_header, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("CSV must have at least 2 numeric columns (x, y1, [y2, ...]).")
    x = arr[:, 0]
    y = arr[:, 1] if arr.shape[1] == 2 else arr[:, 1:].T
    return x, y


def save_results(result: Any, path: str | Path) -> Path:
    """Export a ``BatchFitResult`` (or ``SurfaceFitResult``) to ``.csv`` or ``.json``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    if suffix == ".json":
        if result.is_batch:
            payload = [result.to_dict(index=i) for i in range(result.batch_size)]
        else:
            payload = result.to_dict()
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    if suffix == ".csv":
        raw = result._raw
        pnames = list(result.param_names)
        header = ["curve_index"]
        for p in pnames:
            header.extend([p, f"{p}_err"])
        header.extend(["r2", "adj_r2", "rmse", "mae", "aic", "bic", "n_iter", "converged"])

        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for i in range(result.batch_size):
                row: list[Any] = [i]
                for j in range(len(pnames)):
                    row.extend([float(raw.params[i, j]), float(raw.perr[i, j])])
                row.extend(
                    [
                        float(raw.r2[i]),
                        float(raw.adj_r2[i]),
                        float(raw.rmse[i]),
                        float(raw.mae[i]),
                        float(raw.aic[i]),
                        float(raw.bic[i]),
                        int(raw.n_iter[i]),
                        bool(raw.converged[i]),
                    ]
                )
                writer.writerow(row)
        return out_path

    raise ValueError(f"Unsupported output extension {suffix!r}. Use '.csv' or '.json'.")


def select_roi(
    x: np.ndarray,
    y: np.ndarray,
    x_min: float | None = None,
    x_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(x, y)`` to keep only points inside ``[x_min, x_max]``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.ones(x_arr.shape[-1], dtype=bool)
    if x_min is not None:
        mask &= x_arr >= x_min
    if x_max is not None:
        mask &= x_arr <= x_max
    if not np.any(mask):
        raise ValueError("ROI selection produced 0 points.")
    x_sub = x_arr[mask]
    y_sub = y_arr[mask] if y_arr.ndim == 1 else y_arr[:, mask]
    return x_sub, y_sub


def baseline_als(
    y: np.ndarray,
    lam: float = 1e5,
    p: float = 0.01,
    n_iter: int = 10,
) -> np.ndarray:
    """Asymmetric Least Squares (ALS) baseline estimation (Eilers & Boelens 2005).

    Supports both 1D single spectrum ``(N,)`` and 2D batch spectra ``(B, N)``.
    Returns the estimated smooth baseline of the same shape as ``y``; subtract
    it via ``y_corrected = y - baseline_als(y)``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    is_1d = y_arr.ndim == 1
    y_2d = y_arr[None, :] if is_1d else y_arr
    b_size, n_pts = y_2d.shape
    if n_pts < 3:
        return np.zeros_like(y_arr)

    # Second-difference penalty matrix D^T D of shape (N, N)
    d2 = np.diff(np.eye(n_pts, dtype=np.float64), 2, axis=0)
    penalty = lam * (d2.T @ d2)
    diag_idx = np.arange(n_pts)

    baselines = np.empty_like(y_2d)
    for i in range(b_size):
        yi = y_2d[i]
        w = np.ones(n_pts, dtype=np.float64)
        z = yi.copy()
        for _ in range(n_iter):
            a = penalty.copy()
            a[diag_idx, diag_idx] += w
            z = np.linalg.solve(a, w * yi)
            w = np.where(yi > z, p, 1.0 - p)
        baselines[i] = z

    return baselines[0] if is_1d else baselines
