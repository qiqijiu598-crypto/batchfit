"""Example 2: Automatic model selection with batchfit.compare() and multi-peak Voigt fitting."""

import numpy as np

import batchfit


def main() -> None:
    rng = np.random.default_rng(7)
    x = np.linspace(-6.0, 6.0, 140)
    r = (x - 0.5) / 0.85
    y = 4.2 * (0.65 / (1.0 + r * r) + 0.35 * np.exp(-np.log(2.0) * r * r)) + 0.2
    y += rng.normal(0, 0.05, size=x.shape)

    # Compare candidate peak/curve families automatically by BIC
    cmp = batchfit.compare(x, y, models=["gaussian", "lorentzian", "voigt", "poly4"], criterion="bic")
    print(cmp.summary())
    print()

    # Overlapping double-Gaussian with automatic greedy peak initialization
    y2 = (
        4.0 * np.exp(-0.5 * ((x + 1.5) / 0.8) ** 2)
        + 2.8 * np.exp(-0.5 * ((x - 1.2) / 1.0) ** 2)
        + 0.3
        + rng.normal(0, 0.06, size=x.shape)
    )
    res2 = batchfit.fit("gaussian2", x, y2)
    print(res2.summary())


if __name__ == "__main__":
    main()
