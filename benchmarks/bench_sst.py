"""Run with batchfit, scipy and statsmodels installed."""

from io import StringIO
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import curve_fit
from statsmodels.datasets import elnino

from batchfit import fit


def annual(x, mean, cosine, sine):
    angle = 2 * np.pi * x / 12
    return mean + cosine * np.cos(angle) + sine * np.sin(angle)


def sequential(x, y, initial):
    errors = np.full(len(y), np.nan)
    for i, row in enumerate(y):
        try:
            params, _ = curve_fit(annual, x, row, p0=initial)
        except RuntimeError:
            continue
        errors[i] = np.sqrt(np.mean((annual(x, *params) - row) ** 2))
    return errors


def batched(x, y, initial):
    result = fit(annual, x, y, p0=initial)
    return np.where(result.converged, result.rmse, np.nan)


def main():
    data = elnino.load_pandas().data.set_index("YEAR")
    data.index = data.index.astype(int)
    data = data.dropna()
    x = np.arange(1, 13, dtype=float)
    y = data.to_numpy(dtype=float)
    sample = Path(__file__).resolve().parents[1] / "chrome" / "sst.csv"
    # Verify the offline browser demo against the source.
    buffer = StringIO()
    np.savetxt(
        buffer,
        np.column_stack((x, y[:5].T)),
        delimiter=",",
        fmt="%.2f",
        header="month," + ",".join(map(str, data.index[:5])),
        comments="",
    )
    if buffer.getvalue() != sample.read_text(encoding="utf-8"):
        raise ValueError("Demo differs from statsmodels data")
    print(data.index.min(), data.index.max(), y.shape)
    results = []
    for method in (batched, sequential):
        times = []
        for _ in range(8):
            start = perf_counter()
            errors = method(x, y, [22.0, 0.0, 0.0])
            times.append(perf_counter() - start)
        results.append(errors)
        print(
            method.__name__,
            f"{np.median(times[1:]) * 1000:.3f} ms",
            f"median RMSE {np.nanmedian(errors):.6f} C",
            f"failed {np.count_nonzero(~np.isfinite(errors))}/{len(y)}",
        )
    both = np.isfinite(results).all(axis=0)
    if both.any():
        print("Max paired RMSE difference", np.max(np.abs(results[0][both] - results[1][both])))
    np.testing.assert_allclose(*results, atol=1e-6, rtol=0, equal_nan=False)


if __name__ == "__main__":
    main()
