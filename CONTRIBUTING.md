# Contributing to `batchfit`

Thank you for considering contributing to `batchfit`! Contributions of new scientific models, backend optimizations, UI improvements, documentation, and bug reports are very welcome.

## Development Setup

```bash
git clone https://github.com/qiqijiu598-crypto/batchfit.git
cd batchfit
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ui]"
```

## Running Tests & Linting

Before opening a pull request, please ensure all tests and lint checks pass:

```bash
pytest --cov=batchfit
ruff check src tests benchmarks examples
```

## Adding a New Built-in Model

1. Subclass `Model` in `src/batchfit/models.py` (or `SurfaceModel` in `src/batchfit/surface.py`).
2. Implement vectorized `eval(x, params)`, analytical `jacobian(x, params)`, and `guess(x, y)`.
3. Register the model in `MODEL_REGISTRY` and `list_models()`.
4. Add unit tests verifying that the analytical Jacobian matches finite differences (`_numerical_jacobian`) and that single + batch recovery converges accurately.
