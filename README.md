# batchfit

**Explore curves in your browser and fit batches in Python.** Open a spreadsheet, compare models and export coefficients and errors. Use Python for overlapping peaks, shared parameters, robust losses and 2D surfaces.

[Try Curve Lab](https://qiqijiu598-crypto.github.io/batchfit/) · [Download Chrome ZIP](https://github.com/qiqijiu598-crypto/batchfit/releases/download/v1.3.0/batchfit-chrome-0.3.0.zip) · [Setup guide](docs/chrome.md) · [简体中文](README_CN.md) · [Changelog](CHANGELOG.md)

**Python 1.3.0  ·  Chrome / Web 0.3.0  ·  MIT**

## New in 1.3 · Compact fit summaries

[Open Curve Lab](https://qiqijiu598-crypto.github.io/batchfit/), fit a table, expand **GPT summary**, then review and copy the result. The preview reports model counts, RMSE and selected coefficients without row data or column names. No account or API key is required for this workflow.

[Skills-only plugin ZIP](https://github.com/qiqijiu598-crypto/batchfit/releases/download/v1.3.0/batchfit-plugin-1.3.0.zip) · [CLI, privacy and token benchmark](docs/assistant.md)

The ChatGPT and Codex plugin package is available for evaluation and has no official directory listing yet. On 20 simulated series of 100 points, the CSV used 10,542 tokens and the Python summary used 125. Small tables can grow. Summaries omit information needed to reproduce a fit.

![Curve Lab with sea temperature, flow, spectra, calibration and pollutant examples](docs/assets/curve-lab.gif)

## Try a dataset

Start with monthly sea temperatures in the Niño 1+2 region. Switch years to inspect the seasonal fits. Then select the simulated flow recession to see which model BIC recommends. The web app and extension process your files locally in eight languages.

| Task | Where to start |
|---|---|
| Inspect spreadsheet columns without installing Python | Browser or Chrome extension, first XLSX sheet, CSV or TSV |
| Compare a line, exponential decay and Gaussian peak | Per-series BIC in Curve Lab. Select the 12-month seasonal model separately. |
| Fit complex models or generate publication figures | Python package and optional Streamlit interface |

The flow, pollutant, calibration and spectral datasets are simulated. On 61 years of NOAA data (1950–2010), Python batchfit and a SciPy loop both achieved median RMSE of 0.401394 °C with zero failed fits. [Reproduce the comparison](docs/chrome.md#data-and-reproduction).

## Installation

```bash
# Core vectorized solver (NumPy only)
python -m pip install "batchfit @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"

# With interactive MATLAB cftool-style web UI (Streamlit + Plotly)
python -m pip install "batchfit[ui] @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"

# Optional PyTorch CPU/CUDA backend
python -m pip install "batchfit[torch] @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"
```

From source:
```bash
git clone https://github.com/qiqijiu598-crypto/batchfit.git
cd batchfit
pip install -e ".[dev,ui]"
```

---

## Excel and publication figures

Use a header row, x in the first column and one series per remaining column. Write all results to Excel and export the first curve as SVG, PDF and 600 dpi PNG.

```bash
python -m pip install "batchfit[reports] @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"
```

```python
import batchfit as bf

x, y, names = bf.load_excel("data.xlsx")
result = bf.fit("linear", x, y)
bf.save_excel(result, "results.xlsx", names)
for ext in ("svg", "pdf", "png"):
    bf.save_figure(result, x, y, f"curve.{ext}", index=0)
```

## Quickstart

### 1. Fit 5,000 Noisy Spectra Simultaneously (~18,000 curves/sec on CPU)

```python
import numpy as np
import batchfit

rng = np.random.default_rng(42)
x = np.linspace(-5, 5, 100)
y = (
    rng.uniform(1.5, 5.0, (5000, 1))
    * np.exp(-0.5 * ((x[None, :] - rng.uniform(-1.5, 1.5, (5000, 1))) / rng.uniform(0.5, 1.5, (5000, 1))) ** 2)
    + 0.2
    + rng.normal(0, 0.08, (5000, 100))
)

result = batchfit.fit("gaussian", x, y)
print(result.summary())
```

### 2. Robust fitting and multi-start optimization

```python
# Ignore cosmic-ray spikes across an entire batch via vectorized Cauchy / Huber IRLS
res = batchfit.fit("gaussian", x, y_spiked, loss="cauchy", f_scale=0.3)

# Escape local minima with parallel multi-start LM
res_global = batchfit.fit("damped_sine", x, y_osc, n_starts=8)
```

### 3. Automatic Model Selection (`batchfit.compare`)

```python
cmp = batchfit.compare(x, y_1d, models=["gaussian", "lorentzian", "voigt", "poly4"], criterion="bic")
print(cmp.summary())
best_fit = cmp.best
```

### 4. Multi-Peak Spectroscopy & Batched 2D Surface / PSF Fitting

```python
# Overlapping double-Gaussian or Voigt peaks (automatic greedy peak initialization)
res_peaks = batchfit.fit("gaussian2", x, y_spectrum)
res_voigt = batchfit.fit("voigt", x, y_xrd_peak)

# Fit a single 2D surface (H, W) OR 500 microscopy PSF spots (B, H, W) at once
gx, gy = np.meshgrid(np.linspace(-4, 4, 21), np.linspace(-4, 4, 21))
res_2d = batchfit.fit_surface("gaussian2d", gx, gy, z_images)
print(res_2d.summary())
```

### 5. Custom Equations & One-Click Code Export

```python
# Safe AST-validated math expression string (no arbitrary eval)
res = batchfit.fit("a * exp(-b * x) + c * x + d", x, y_1d, p0=[2.0, 0.5, 0.1, 0.2])

# Generate standalone reproducible Python script (MATLAB cftool "Generate Code")
print(res.to_code())
```

### 6. Launch the Interactive `cftool` Web Workbench

```bash
batchfit ui
```

---

## Benchmark (Pure NumPy CPU vs `scipy.optimize.curve_fit`)

Measured with `python benchmarks/bench_vs_scipy.py` (noisy 4-parameter Gaussian spectra, 100 points/curve, Python 3.12 + NumPy 2.5):

| Batch Size (B) | Points (N) | `batchfit` (ms) | `scipy.curve_fit` loop (ms) | Speedup | Throughput (curves/s) | Median $R^2$ |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 100 | 6.4 | 15.5 | **2.4x** | 15,725 | 0.99429 |
| 1,000 | 100 | 55.8 | 146.7 | **2.6x** | 17,934 | 0.99471 |
| 5,000 | 100 | 280.9 | 747.8 | **2.7x** | 17,798 | 0.99452 |

*(L2-cache-friendly chunking keeps peak RAM flat even for 100,000+ curves, while `backend="cuda"` unlocks GPU batched solves via PyTorch.)*

---

## Built-in Scientific Models

<img src="docs/assets/models_gallery.svg" alt="batchfit scientific models gallery: ALS baseline + Voigt, damped sine multi-start, Michaelis-Menten, 2D Gaussian PSF" width="100%"/>

<br/>

All built-in models ship with **vectorized analytical Jacobians** and **automatic initial guess estimators** (see full [Model Reference](docs/models.md)):

| Model Name | Formula | Domain |
|---|---|---|
| `linear`, `poly2`..`poly12` | $\sum c_k x^k$ | General regression |
| `exponential`, `double_exponential` | $a_1 e^{b_1 x} + a_2 e^{b_2 x} + c$ | FLIM / decay kinetics |
| `power` | $a x^b + c$ | Scaling laws |
| `gaussian`, `lorentzian` | Peak profiles + baseline $c$ | Spectroscopy / chromatography |
| `voigt` (`pseudo_voigt`) | $A[\eta L(x) + (1-\eta) G(x)] + c$ | XRD / XPS / Raman |
| `gaussian2`..`12`, `lorentzian<K>`, `voigt<K>` | $\sum_{k=1}^K \text{Peak}_k(x) + c$ | Overlapping multi-peak spectra |
| `logistic` (`sigmoid`) | $L / (1 + e^{-k(x-x_0)}) + c$ | Dose-response / growth curves |
| `sine`, `damped_sine` | $A e^{-\gamma x} \sin(\omega x + \phi) + c$ | NMR FID / optics / oscillators |
| `michaelis_menten` (`mm`) | $V_{\max} x / (K_m + x)$ | Enzyme kinetics |
| `plane2d`, `poly2d`, `gaussian2d` | 2D surfaces & PSF spots (`fit_surface`) | Microscopy / astronomy / optics |
| Custom 1D / 2D expression | `"a * exp(-b*x) + c"` / `"a*x^2 + b*y^2 + c"` | Arbitrary equations |

---

## Documentation & Examples

- **Guides**: [Quickstart & Preprocessing (ROI / ALS Baseline)](docs/quickstart.md) · [Built-in Models Math Reference](docs/models.md) · [Scientific Ecosystem & Extensibility](docs/ecosystem.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
- **Runnable Examples** ([`examples/`](examples/)):
  - [`01_hyperspectral_batch.py`](examples/01_hyperspectral_batch.py) — 2,000 cosmic-ray-spiked spectra with robust Cauchy LM
  - [`02_xrd_multipeak_and_compare.py`](examples/02_xrd_multipeak_and_compare.py) — Auto BIC model selection + multi-peak decomposition
  - [`03_microscopy_2d_psf.py`](examples/03_microscopy_2d_psf.py) — Batched 2D Gaussian PSF localization on 500 spots

---

## Citation

If you use `batchfit` in academic work, please use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or:

```bibtex
@software{batchfit2026,
  author = {qiqijiu598-crypto},
  title = {batchfit: Vectorized Batched Levenberg-Marquardt Solver and Interactive Curve Fitting Tool},
  year = {2026},
  url = {https://github.com/qiqijiu598-crypto/batchfit}
}
```

## License

MIT License — see [LICENSE](LICENSE).
