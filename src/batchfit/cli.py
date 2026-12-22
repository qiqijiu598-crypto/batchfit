"""Command-line interface for batchfit."""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import batchfit
from batchfit.models import get_model


def _cmd_ui(args: argparse.Namespace) -> int:
    try:
        import pandas  # noqa: F401
        import plotly  # noqa: F401
        import streamlit  # noqa: F401
    except ImportError:
        print(
            'UI dependencies are not installed.\nInstall them with: pip install "batchfit[ui]"',
            file=sys.stderr,
        )
        return 1

    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        str(args.host),
    ]
    return subprocess.call(cmd)


def _cmd_bench(args: argparse.Namespace) -> int:
    b = args.curves
    n = args.points
    rng = np.random.default_rng(42)
    x = np.linspace(-5.0, 5.0, n)
    amps = rng.uniform(1.5, 5.0, size=(b, 1))
    mus = rng.uniform(-1.5, 1.5, size=(b, 1))
    sigs = rng.uniform(0.5, 1.5, size=(b, 1))
    offs = rng.uniform(0.0, 0.8, size=(b, 1))
    y = (
        amps * np.exp(-0.5 * ((x[None, :] - mus) / sigs) ** 2)
        + offs
        + rng.normal(0, 0.08, size=(b, n))
    )

    # Warmup
    batchfit.fit("gaussian", x, y[:10])

    t0 = time.perf_counter()
    res = batchfit.fit("gaussian", x, y)
    t_batch = time.perf_counter() - t0

    print(f"batchfit benchmark: {b:,} Gaussian curves x {n} points")
    print(f"  batchfit (vectorized): {t_batch * 1000:8.2f} ms  ({b / t_batch:,.0f} curves/s)")
    print(
        f"  converged: {int(np.sum(res.converged))}/{b} | median R² = {float(np.median(res.r2)):.6f}"
    )

    try:
        from scipy.optimize import curve_fit

        def _g(xv: np.ndarray, A: float, mu: float, sig: float, c: float) -> np.ndarray:
            return A * np.exp(-0.5 * ((xv - mu) / sig) ** 2) + c

        p0_all = get_model("gaussian").guess(x[None, :], y)
        t0 = time.perf_counter()
        for i in range(b):
            with contextlib.suppress(Exception):
                curve_fit(_g, x, y[i], p0=p0_all[i], maxfev=400)
        t_scipy = time.perf_counter() - t0
        print(f"  scipy.curve_fit loop : {t_scipy * 1000:8.2f} ms  ({b / t_scipy:,.0f} curves/s)")
        print(f"  speedup              : {t_scipy / t_batch:.1f}x")
    except ImportError:
        print("  (Install scipy to compare directly against scipy.optimize.curve_fit)")

    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    try:
        print(batchfit.summarize_file(args.path, model=args.model, limit=args.limit))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="batchfit",
        description="Vectorized batched Levenberg-Marquardt solver + MATLAB cftool-style UI.",
    )
    parser.add_argument("--version", action="version", version=f"batchfit {batchfit.__version__}")
    sub = parser.add_subparsers(dest="command")

    p_ui = sub.add_parser("ui", help="Launch the interactive MATLAB cftool-style web UI.")
    p_ui.add_argument("--port", type=int, default=8501, help="Port to serve Streamlit on.")
    p_ui.add_argument("--host", type=str, default="localhost", help="Host address.")
    p_ui.set_defaults(func=_cmd_ui)

    p_bench = sub.add_parser("bench", help="Run a batch fitting speed benchmark.")
    p_bench.add_argument("--curves", type=int, default=2000, help="Number of curves in batch.")
    p_bench.add_argument("--points", type=int, default=100, help="Points per curve.")
    p_bench.set_defaults(func=_cmd_bench)

    p_summary = sub.add_parser("summary", help="Fit CSV/TSV locally and emit compact JSON")
    p_summary.add_argument("path", type=Path)
    p_summary.add_argument("--model", choices=["linear", "gaussian", "exponential"], required=True)
    p_summary.add_argument("--limit", type=int, default=3)
    p_summary.set_defaults(func=_cmd_summary)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
