# Scientific Ecosystem & Extensibility Guide

`batchfit` keeps its core **NumPy-only** and fast for vectorized batched Levenberg-Marquardt nonlinear least squares, multi-peak spectroscopy, 2D surface/PSF fitting, robust IRLS, global shared-parameter fitting, and interactive `cftool`-style exploration.

For specialized workflows that require heavy external runtimes (symbolic equation discovery, full Bayesian MCMC posterior sampling, NURBS/splines, or evolutionary global optimization), `batchfit` pairs cleanly with these open-source libraries:

| Specialized Task | Recommended Library | Official Link | How to Pair with `batchfit` |
|---|---|---|---|
| **Symbolic Regression** (discover unknown formulas from data) | **PySR** | https://github.com/MilesCranmer/PySR | Discover formula string with PySR -> pass directly into `batchfit.fit(expr, x, y_batch)` for 10,000-curve batch fitting! |
| **Bayesian MCMC / Full Posteriors** | **PyMC** / **emcee** | https://www.pymc.io · https://emcee.readthedocs.io | Use `batchfit.fit()` to find fast MAP/LM initial points (`res.params`, `res.perr`) to warm-start MCMC walkers. |
| **Splines, NURBS & Non-Parametric Smoothing** | **SciPy `interpolate`** | https://docs.scipy.org/doc/scipy/reference/interpolate.html | Use `UnivariateSpline` / `BSpline` for non-parametric curves where no analytical equation exists. |
| **Derivative-Free Global Optimization** (DE / Simulated Annealing) | **SciPy `optimize`** / **Optuna** | https://docs.scipy.org/doc/scipy/reference/optimize.html · https://optuna.org | Find coarse global basins -> refine rapidly with `batchfit.fit(..., p0=coarse_p0)`. |
| **Autodiff GPU Batched Solvers** | **PyTorch** / **JAX** / **Optimistix** | https://pytorch.org · https://github.com/patrick-kidger/optimistix | Install `pip install "batchfit[torch]"` and pass `backend="cuda"` directly to `batchfit.fit()`. |
| **Exact Faddeeva Voigt Function (`wofz`)** | **SciPy `special.wofz`** | https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.wofz.html | Wrap `scipy.special.wofz` in `batchfit.CustomModel.from_callable(...)` if exact Faddeeva convolution is required instead of `PseudoVoigt`. |
| **Interactive Online Hosting** | **Hugging Face Spaces** / **Streamlit Cloud** | https://huggingface.co/spaces · https://streamlit.io/cloud | Deploy `src/batchfit/ui/app.py` directly for a zero-install browser `cftool`. |
