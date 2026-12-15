"""Reproducible Python code generator (MATLAB cftool 'Generate Code' equivalent)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from batchfit.models import CustomModel, Model


def generate_code(
    model: Model,
    is_batch: bool = False,
    p0: np.ndarray | Sequence[float] | None = None,
    bounds: tuple[Sequence[float] | float, Sequence[float] | float] | None = None,
    max_iter: int = 100,
    ftol: float = 1e-8,
    backend: str = "numpy",
    data_source: str = "data.csv",
) -> str:
    """Generate a clean, standalone Python script that reproduces the fit."""
    lines: list[str] = [
        '"""Auto-generated curve fitting script from batchfit."""',
        "",
        "import numpy as np",
        "import batchfit",
        "",
    ]

    if is_batch:
        lines.extend(
            [
                "# Load your batch dataset (x: shape (N,), y: shape (B, N))",
                "# Example: CSV with first column 'x' and remaining columns as curves",
                f"# data = np.loadtxt({data_source!r}, delimiter=',', skiprows=1)",
                "# x = data[:, 0]",
                "# y = data[:, 1:].T  # shape (B, N)",
                "x = np.linspace(0, 10, 100)",
                "y = np.zeros((10, 100))  # replace with your (B, N) array",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "# Load your 1D dataset (x: shape (N,), y: shape (N,))",
                f"# data = np.loadtxt({data_source!r}, delimiter=',', skiprows=1)",
                "# x, y = data[:, 0], data[:, 1]",
                "x = np.linspace(0, 10, 100)",
                "y = np.zeros(100)  # replace with your 1D array",
                "",
            ]
        )

    if isinstance(model, CustomModel):
        model_expr = f"batchfit.CustomModel.from_expression({model.formula!r}, param_names={list(model.param_names)!r})"
    else:
        model_expr = repr(model.name)

    fit_args = [f"    {model_expr},", "    x,", "    y,"]
    if p0 is not None:
        p0_arr = np.asarray(p0, dtype=np.float64)
        if p0_arr.ndim == 1:
            p0_list = [round(float(v), 6) for v in p0_arr]
            fit_args.append(f"    p0={p0_list!r},")
    if bounds is not None:
        low, high = bounds
        low_list = [float(v) for v in np.broadcast_to(np.asarray(low, dtype=float), (model.n_params,))]
        high_list = [float(v) for v in np.broadcast_to(np.asarray(high, dtype=float), (model.n_params,))]
        fit_args.append(f"    bounds=({low_list!r}, {high_list!r}),")
    if max_iter != 100:
        fit_args.append(f"    max_iter={max_iter},")
    if ftol != 1e-8:
        fit_args.append(f"    ftol={ftol},")
    if backend != "numpy":
        fit_args.append(f"    backend={backend!r},")

    lines.append("result = batchfit.fit(")
    lines.extend(fit_args)
    lines.append(")")
    lines.append("")
    lines.append("print(result.summary())")
    lines.append("y_pred = result.predict(x)")
    lines.append("")
    return "\n".join(lines)
