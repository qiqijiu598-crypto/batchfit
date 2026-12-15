# Changelog

All notable changes to `batchfit` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-15

### Added
- **Robust batched IRLS losses** (`loss="cauchy" | "huber" | "soft_l1"`, `f_scale`) in `batched_lm` and `batchfit.fit` for outlier- and cosmic-ray-resistant batch fitting.
- **Parallel multi-start global fitting** (`n_starts`, `start_scale`, `seed`) to escape local minima on tough curves.
- **Automatic model selection** via `batchfit.compare(x, y, models=..., criterion="bic"|"aic"|"rmse"|"adj_r2")`.
- **Expanded scientific model library** with vectorized analytical Jacobians and auto-guesses:
  - `PseudoVoigt` (`voigt` / `pseudo_voigt`) for XRD/XPS/Raman spectroscopy
  - `MultiPeak` (`gaussian2`..`12`, `lorentzian<K>`, `voigt<K>`) with greedy residual peak-finding
  - `DampedSine` (`damped_sine`) and `MichaelisMenten` (`michaelis_menten` / `mm`)
- **2D Surface & batched PSF fitting** (`batchfit.fit_surface`) with `Plane2D`, `Poly2D`, `Gaussian2D`, and safe `CustomSurfaceModel`.
- **Spike-resistant 3-point median filter** in `Gaussian.guess` (improving convergence on cosmic-ray-contaminated spectra to >99.5%).
- Interactive **2D Surface Fit** tab and Voigt/Multi-Peak demo datasets in `batchfit ui`.
- Publication-grade real-data SVG showcase (`docs/assets/hero_showcase.svg`), runnable `examples/`, bilingual `README.md` / `README_CN.md`, and PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`).

## [0.1.0] - 2026-12-15

### Added
- Core vectorized batched Levenberg-Marquardt solver (`batched_lm`) with per-curve adaptive Nielsen damping, L2-cache-friendly chunking, box bounds, weighted least squares, NaN/singular-matrix safety, and full covariance / 95% CI / $R^2$ / Adj $R^2$ / RMSE / MAE / AIC / BIC diagnostics.
- Pluggable compute backends: pure-NumPy default (`NumPyBackend`) and optional PyTorch CPU/CUDA (`TorchBackend`).
- Built-in 1D models with analytical Jacobians (`linear`, `poly2..12`, `exponential`, `double_exponential`, `power`, `gaussian`, `lorentzian`, `logistic`, `sine`) plus safe AST-validated `CustomModel`.
- Unified `batchfit.fit()` API, MATLAB `cftool`-style Python code generator (`result.to_code()`), CLI (`batchfit ui`, `batchfit bench`), and Streamlit + Plotly interactive workbench.
