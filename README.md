# batchfit

[![CI](https://github.com/qiqijiu598-crypto/batchfit/actions/workflows/ci.yml/badge.svg)](https://github.com/qiqijiu598-crypto/batchfit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Vectorized batched Levenberg-Marquardt nonlinear least-squares solver + interactive MATLAB `cftool`-style web UI for Python.**

Fit a single curve with one line of code—or fit **10,000+ spectra, fluorescence decays, or pixel time-series simultaneously** in pure NumPy, with an optional Streamlit UI for point-and-click exploration and one-click Python code export.

---

## Why `batchfit`?

In scientific Python, researchers typically face two pain points:
1. **Batch fitting is slow in Python loops**: Fitting thousands of curves (hyperspectral imaging, Raman/XPS spectra, FLIM pixels, dose-response plates) with `for i in range(B): scipy.optimize.curve_fit(...)` spends most of its time in Python/SciPy call overhead.
2. **No lightweight MATLAB `cftool` equivalent**: Exploring models, checking residuals, comparing $R^2$ / AIC / BIC, and exporting clean reproducible Python code usually requires writing boilerplate scripts from scratch.

`batchfit` solves both in **one clean package**:
- **Core engine (`pip install batchfit`)**: Zero heavy dependencies (only `numpy`). Vectorized batched Levenberg-Marquardt with per-curve adaptive Nielsen damping, analytical Jacobians, vectorized finite differences, box bounds, weighted fits, full covariance / 95% CI, and pluggable `torch`/`cuda` backend support.
- **Interactive UI (`pip install "batchfit[ui]"`)**: Launch `batchfit ui` to open a MATLAB `cftool`-inspired Streamlit + Plotly workbench with CSV upload, custom equation editor, residual diagnostics, batch histograms, and **Generate Code**.

---

## Installation

```bash
# Core vectorized solver (NumPy only)
pip install batchfit

# With interactive MATLAB cftool-style web UI
pip install "batchfit[ui]"

# Optional PyTorch CPU/CUDA backend
pip install "batchfit[torch]"
```

For local development:
```bash
git clone https://github.com/qiqijiu598-crypto/batchfit.git
cd batchfit
pip install -e ".[dev,ui]"
```

---

## Quickstart

### 1. Single Curve or Batch Fitting (Python API)

```python
import numpy as np
import batchfit

# Fit 2,000 noisy Gaussian spectra simultaneously
rng = np.random.default_rng(42)
x = np.linspace(-5, 5, 100)
amps = rng.uniform(1.5, 5.0, size=(2000, 1))
mus = rng.uniform(-1.5, 1.5, size=(2000, 1))
sigs = rng.uniform(0.5, 1.5, size=(2000, 1))
y = amps * np.exp(-0.5 * ((x[None, :] - mus) / sigs) ** 2) + 0.2 + rng.normal(0, 0.08, size=(2000, 100))

result = batchfit.fit("gaussian", x, y)
print(result.summary())
```

### 2. Multi-Peak Spectroscopy (Voigt / Double Gaussian) & 2D Surface Fitting

```python
# Overlapping double-Gaussian spectrum with automatic greedy peak initialization
res_peaks = batchfit.fit("gaussian2", x, y_spectrum)

# Pseudo-Voigt peak (XRD / XPS / Raman)
res_voigt = batchfit.fit("voigt", x, y_peak)

# 2D Surface fitting (single or batch of 1,000 2D Gaussian PSF spots)
gx, gy = np.meshgrid(np.linspace(-4, 4, 25), np.linspace(-4, 4, 25))
res_2d = batchfit.fit_surface("gaussian2d", gx, gy, z_images)  # z_images: (H, W) or (B, H, W)
print(res_2d.summary())
```

### 3. Custom Equation or Python Function

```python
# Safe math expression string
res = batchfit.fit("a * exp(-b * x) + c * x + d", x, y_1d, p0=[2.0, 0.5, 0.1, 0.2])

# Or any scipy-style Python callable
def my_model(x, a, b, c):
    return a / (1.0 + np.exp(-b * (x - c)))

res = batchfit.fit(my_model, x, y_1d, p0=[1.0, 1.0, 0.0], bounds=([0, 0, -10], [10, 10, 10]))
print(res.to_code())  # Export standalone reproducible Python script
```

### 4. Interactive MATLAB `cftool`-style Web UI

```bash
batchfit ui
```

### 5. CLI Benchmark

```bash
batchfit bench --curves 2000 --points 100
```

---

## Benchmark (Pure NumPy CPU vs `scipy.optimize.curve_fit`)

Measured with `python benchmarks/bench_vs_scipy.py` (noisy 4-parameter Gaussian spectra, 100 points/curve, Python 3.12 + NumPy 2.5):

| Batch Size (B) | Points (N) | `batchfit` (ms) | `scipy.curve_fit` loop (ms) | Speedup | Throughput (curves/s) | Median R² |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 100 | 6.4 | 15.5 | **2.4x** | 15,725 | 0.99429 |
| 1,000 | 100 | 55.8 | 146.7 | **2.6x** | 17,934 | 0.99471 |
| 5,000 | 100 | 280.9 | 747.8 | **2.7x** | 17,798 | 0.99452 |

*(And because `batchfit` uses L2-cache-friendly chunking, peak RAM stays flat even for 100,000+ curves, while `backend="cuda"` unlocks GPU batched solves via PyTorch.)*

---

## Built-in Models

All built-in models ship with **vectorized analytical Jacobians** and **automatic initial guess estimators**:

| Model Name | Formula | Parameters |
|---|---|---|
| `linear` | $a x + b$ | `a, b` |
| `poly2` .. `poly12` | $c_0 + c_1 x + \dots + c_d x^d$ | `c0, c1, ...` |
| `exponential` (`exp`) | $a e^{b x} + c$ | `a, b, c` |
| `double_exponential` (`exp2`) | $a_1 e^{b_1 x} + a_2 e^{b_2 x} + c$ | `a1, b1, a2, b2, c` |
| `power` | $a x^b + c$ | `a, b, c` |
| `gaussian` (`gauss`) | $A \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right) + c$ | `A, mu, sigma, c` |
| `lorentzian` (`lorentz`) | $A \frac{\gamma^2}{(x-x_0)^2 + \gamma^2} + c$ | `A, x0, gamma, c` |
| `voigt` (`pseudo_voigt`) | $A[\eta L(x) + (1-\eta) G(x)] + c$ (XRD/XPS/Raman) | `A, x0, gamma, eta, c` |
| `gaussian2`..`gaussian12`, `lorentzian<K>`, `voigt<K>` | $\sum_{k=1}^K \text{Peak}_k(x) + c$ (greedy peak guess) | `A1, ..., c` |
| `logistic` (`sigmoid`) | $\frac{L}{1 + e^{-k(x-x_0)}} + c$ | `L, k, x0, c` |
| `sine` (`sin`) | $A \sin(\omega x + \phi) + c$ | `A, omega, phi, c` |
| `damped_sine` | $A e^{-\gamma x} \sin(\omega x + \phi) + c$ | `A, gamma, omega, phi, c` |
| `michaelis_menten` (`mm`) | $\frac{V_{\max} x}{K_m + x}$ (enzyme kinetics) | `Vmax, Km` |
| **2D Surfaces** (`fit_surface`) | `plane2d`, `poly2d`, `gaussian2d`, or custom `"f(x, y)"` | 2D / batch `(B, H, W)` |
| Custom 1D formula | Any safe math expression (`"a * exp(-b*x) + c"`) | Auto-detected |

---

## Architecture

```text
batchfit/
├── src/batchfit/
│   ├── solver.py      # Vectorized batched LM (Nielsen damping, active-set masking, bounds, stats)
│   ├── backends.py    # Pure NumPy backend + optional PyTorch CPU/CUDA backend
│   ├── models.py      # Analytical-Jacobian model library + safe AST CustomModel
│   ├── api.py         # Unified 1D / 2D batchfit.fit() & BatchFitResult
│   ├── codegen.py     # MATLAB cftool-style standalone Python code generator
│   ├── cli.py         # `batchfit ui` and `batchfit bench` CLI
│   └── ui/app.py      # Streamlit + Plotly interactive workbench
├── tests/             # pytest suite (solver, Jacobians, bounds, custom models, codegen)
└── benchmarks/        # Reproducible benchmarks vs scipy.optimize.curve_fit
```

---

## License

MIT License — see [LICENSE](LICENSE).
