# Changelog

All notable changes to `batchfit` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-22

- Curve Lab 0.3.0 adds eight-language summary previews and manual copying.
- Python adds compact_summary, summarize_file and the batchfit summary command.
- A skills-only plugin ZIP bundles the Python solver and a constrained CSV/TSV runner.
- Added a reproducible token benchmark, summary tests and privacy guidance.

## [1.2.0] - 2026-12-22

### Added

- Optional Python reports with Excel import/export and SVG, PDF and 600 dpi PNG figures.
- Curve Lab 0.2.0 for the web and Chrome. Eight interface languages, XLSX support, exponential decay, Gaussian peaks and per-series BIC selection.
- NOAA sea temperature comparison with SciPy and four simulated teaching examples.
- Browser tests and a Python workbook and figure round-trip test.

### Installation

Use the GitHub release or source archive. The core still requires only NumPy.

## [1.1.0] - 2026-12-15

### Added
- **Global Shared-Parameter Fitting (`batchfit.fit_global`)**: Jointly fit $B$ curves with arbitrary shared global parameters (e.g. shared peak center/width or shared decay rate) and per-curve local parameters, using coupled analytical Jacobians.
- **Delta-Method 95% Functional Confidence Bands (`result.confidence_band(x_new)`)**: Fast vectorized uncertainty propagation $\text{Var}(\hat{y}(x)) = \text{diag}(J \Sigma J^T)$ for both 1D and batched fits.
- **Expanded Scientific Model Suite (24+ built-in models with exact analytical Jacobians & auto-guesses)**:
  - `Hill` (`hill`): 4-parameter pharmacology/biochemistry binding & dose-response
  - `Arrhenius` (`arrhenius`): Physical chemistry & materials activation kinetics
  - `StretchedExponential` (`stretched_exp` / `kww`): Kohlrausch-Williams-Watts polymer/FLIM relaxation
  - `Weibull` (`weibull`): Reliability & cumulative growth curves
  - `AsymmetricGaussian` (`skew_gaussian` / `bigaussian`): HPLC / chromatography asymmetric peaks
  - `Fourier` (`fourier1`..`fourier8`): MATLAB `cftool`-style harmonic Fourier series
  - `RotatedGaussian2D` (`gaussian2d_rot`): Rotated 2D elliptical Gaussian for laser beam profiling & microscopy PSF
- **Data I/O & Spectroscopy Preprocessing (`batchfit.io`)**: `load_csv`, `save_results` (CSV/JSON), `select_roi`, and `baseline_als` (Asymmetric Least Squares baseline estimation).
- **Upgraded Interactive `cftool` UI**: ROI X-range slider, ALS baseline toggle, Robust Loss & Multi-Start controls, and interactive **Auto Compare Models** tab.
- **Complete Docs & Community Health**: `docs/quickstart.md`, `docs/models.md`, `docs/ecosystem.md` (integration guide with PySR, PyMC, emcee, JAX, SciPy), 4-panel `docs/assets/models_gallery.svg`, `CITATION.cff`, and GitHub Issue templates.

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
