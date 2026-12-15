"""Reproducible benchmark: batchfit vectorized LM vs scipy.optimize.curve_fit loop.

Run:
    python benchmarks/bench_vs_scipy.py
"""

from __future__ import annotations

import contextlib
import time

import numpy as np

import batchfit
from batchfit.models import get_model


def _bench_gaussian(batch_size: int, n_points: int = 100) -> dict[str, float]:
    rng = np.random.default_rng(42)
    x = np.linspace(-5.0, 5.0, n_points)
    amps = rng.uniform(1.5, 5.0, size=(batch_size, 1))
    mus = rng.uniform(-1.5, 1.5, size=(batch_size, 1))
    sigs = rng.uniform(0.5, 1.5, size=(batch_size, 1))
    offs = rng.uniform(0.0, 0.8, size=(batch_size, 1))
    y = amps * np.exp(-0.5 * ((x[None, :] - mus) / sigs) ** 2) + offs + rng.normal(0, 0.08, size=(batch_size, n_points))

    # Warmup
    batchfit.fit("gaussian", x, y[:8])

    t0 = time.perf_counter()
    res = batchfit.fit("gaussian", x, y)
    t_batch = time.perf_counter() - t0

    out = {
        "batch_size": float(batch_size),
        "batchfit_ms": t_batch * 1000.0,
        "batchfit_cps": batch_size / t_batch,
        "conv_pct": 100.0 * float(np.mean(res.converged)),
        "median_r2": float(np.median(res.r2)),
    }

    try:
        from scipy.optimize import curve_fit

        def _g(xv: np.ndarray, A: float, mu: float, sig: float, c: float) -> np.ndarray:
            return A * np.exp(-0.5 * ((xv - mu) / sig) ** 2) + c

        p0_all = get_model("gaussian").guess(x[None, :], y)
        t0 = time.perf_counter()
        for i in range(batch_size):
            with contextlib.suppress(Exception):
                curve_fit(_g, x, y[i], p0=p0_all[i], maxfev=400)
        t_scipy = time.perf_counter() - t0
        out["scipy_ms"] = t_scipy * 1000.0
        out["speedup"] = t_scipy / t_batch
    except ImportError:
        out["scipy_ms"] = float("nan")
        out["speedup"] = float("nan")

    return out


def main() -> None:
    print("| Batch Size (B) | Points (N) | `batchfit` (ms) | `scipy.curve_fit` loop (ms) | Speedup | Throughput (curves/s) | Median R² |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for b in (100, 1000, 5000):
        r = _bench_gaussian(b, n_points=100)
        scipy_str = f"{r['scipy_ms']:.1f}" if np.isfinite(r["scipy_ms"]) else "N/A"
        spd_str = f"**{r['speedup']:.1f}x**" if np.isfinite(r["speedup"]) else "N/A"
        print(
            f"| {int(r['batch_size']):,} | 100 | {r['batchfit_ms']:.1f} | {scipy_str} | "
            f"{spd_str} | {r['batchfit_cps']:,.0f} | {r['median_r2']:.5f} |"
        )


if __name__ == "__main__":
    main()
