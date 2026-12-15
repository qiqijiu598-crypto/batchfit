"""Example 1: Batch fitting 2,000 noisy Raman/Gaussian spectra + cosmic-ray spike immunity."""

import time

import numpy as np

import batchfit


def main() -> None:
    rng = np.random.default_rng(42)
    b, n = 2000, 100
    x = np.linspace(-5.0, 5.0, n)

    amps = rng.uniform(2.0, 5.0, size=(b, 1))
    mus = rng.uniform(-1.5, 1.5, size=(b, 1))
    sigs = rng.uniform(0.5, 1.4, size=(b, 1))
    offs = rng.uniform(0.1, 0.6, size=(b, 1))
    y = amps * np.exp(-0.5 * ((x[None, :] - mus) / sigs) ** 2) + offs
    y += rng.normal(0, 0.08, size=y.shape)

    # Inject random cosmic-ray spikes into every spectrum
    spike_cols = rng.integers(0, n, size=b)
    y[np.arange(b), spike_cols] += rng.uniform(3.0, 6.0, size=b)

    t0 = time.perf_counter()
    res = batchfit.fit("gaussian", x, y, loss="cauchy", f_scale=0.3)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Fitted {b:,} spiked spectra in {dt_ms:.1f} ms ({b / (dt_ms / 1000):.0f} curves/s)")
    print(res.summary(index=0))


if __name__ == "__main__":
    main()
