# `batchfit` Quickstart Guide

## 1. Loading Real Data, ROI Selection, and ALS Baseline Subtraction

```python
import batchfit

# Load CSV: col 0 = x, col 1..B = y curves
x, y = batchfit.load_csv("raman_spectra.csv")

# Restrict to Region of Interest [400, 1800] cm^-1
x_roi, y_roi = batchfit.select_roi(x, y, x_min=400.0, x_max=1800.0)

# Remove smooth fluorescence background via Asymmetric Least Squares (Eilers 2005)
y_corr = y_roi - batchfit.baseline_als(y_roi, lam=1e5, p=0.01)

# Fit all spectra simultaneously with Cauchy robust loss (ignores cosmic-ray spikes)
res = batchfit.fit("voigt", x_roi, y_corr, loss="cauchy", f_scale=0.3)
batchfit.save_results(res, "fitted_voigt.csv")
```

## 2. Escaping Local Minima with Multi-Start Global LM

```python
res = batchfit.fit("damped_sine", x, y, n_starts=12, start_scale=0.35)
print(res.summary())
```

## 3. Automatic Model Selection (`batchfit.compare`)

```python
cmp = batchfit.compare(
    x,
    y_1d,
    models=["linear", "poly2", "exponential", "gaussian", "lorentzian", "voigt"],
    criterion="bic",
)
print(cmp.summary())
best = cmp.best
```

## 4. Batched 2D Surface & PSF Localization (`fit_surface`)

```python
import numpy as np
import batchfit

gx, gy = np.meshgrid(np.linspace(-4, 4, 21), np.linspace(-4, 4, 21))
# z_stack has shape (B, 21, 21) — e.g. 500 fluorescence PSF spots
res_2d = batchfit.fit_surface("gaussian2d", gx, gy, z_stack)
print(res_2d.summary(index=0))
```

## 5. Launching the MATLAB `cftool`-Style Web UI

```bash
pip install "batchfit[ui]"
batchfit ui
```
