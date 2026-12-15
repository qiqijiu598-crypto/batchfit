"""Example 3: Batched 2D Gaussian PSF localization for 500 microscopy spots."""

import time

import numpy as np

import batchfit


def main() -> None:
    rng = np.random.default_rng(12)
    b = 500
    gx, gy = np.meshgrid(np.linspace(-4.0, 4.0, 17), np.linspace(-4.0, 4.0, 17))

    amps = rng.uniform(3.0, 8.0, size=(b, 1, 1))
    x0 = rng.uniform(-1.0, 1.0, size=(b, 1, 1))
    y0 = rng.uniform(-1.0, 1.0, size=(b, 1, 1))
    sx = rng.uniform(0.7, 1.3, size=(b, 1, 1))
    sy = rng.uniform(0.7, 1.3, size=(b, 1, 1))
    bg = rng.uniform(0.2, 0.8, size=(b, 1, 1))

    z = amps * np.exp(-0.5 * (((gx[None] - x0) / sx) ** 2 + ((gy[None] - y0) / sy) ** 2)) + bg
    z += rng.normal(0, 0.1, size=z.shape)

    t0 = time.perf_counter()
    res = batchfit.fit_surface("gaussian2d", gx, gy, z)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Localized {b} 2D PSF spots (17x17 px) in {dt_ms:.1f} ms ({b / (dt_ms / 1000):.0f} spots/s)")
    print(res.summary(index=0))


if __name__ == "__main__":
    main()
