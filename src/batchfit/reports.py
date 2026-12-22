"""Optional Excel and publication figure helpers. Install batchfit[reports]."""

from pathlib import Path

import numpy as np


def load_excel(path, sheet_name=0):
    """Read a header row followed by x and one or more complete y columns."""
    import pandas as pd

    frame = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl", header=None)
    if frame.shape[0] < 3 or frame.shape[1] < 2 or frame.iloc[0].isna().any():
        raise ValueError("Expected a header, x and one or more series")
    names = [str(v).strip() for v in frame.iloc[0]]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Column names must be nonempty and unique")
    values = frame.iloc[1:].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expected complete finite numeric values")
    return values[:, 0], values[:, 1:].T, names[1:]


def save_excel(result, path, names=None):
    """Write fitted parameters and diagnostics, preserving series names as text."""
    frame = result.to_dataframe()
    if names is not None:
        frame.insert(0, "series_name", list(names))
    import pandas as pd

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Fits")
        for row in writer.sheets["Fits"]:
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"


def save_figure(result, x, y, path, *, index=0, xlabel="x", ylabel="y"):
    """Export one fitted curve on a shared x grid as SVG, PDF or 600 dpi PNG."""
    from matplotlib.figure import Figure

    if Path(path).suffix.lower() not in {".svg", ".pdf", ".png"}:
        raise ValueError("Expected .svg, .pdf or .png")
    x = np.asarray(x, dtype=float)
    rows = np.atleast_2d(y)
    if x.ndim != 1 or rows.shape != (result.batch_size, len(x)):
        raise ValueError("Expected shared x and matching series")
    grid = np.linspace(np.nanmin(x), np.nanmax(x), 800)
    predicted = np.atleast_2d(result.predict(grid))[index]
    fig = Figure(figsize=(6, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.scatter(x, rows[index], s=14, color="#2155a4", label="Observed")
    ax.plot(grid, predicted, color="#008574", label="Fit")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=600)
