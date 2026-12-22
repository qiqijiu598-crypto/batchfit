"""Small, deterministic fit summaries for language models and reports."""

import csv
import json
from pathlib import Path

import numpy as np

from batchfit.api import fit


def compact_summary(result, *, limit=3):
    """Report fit quality and up to limit high-error fits, without source rows."""
    if not isinstance(limit, int) or not 0 <= limit <= 10:
        raise ValueError("limit must be an integer from 0 through 10")
    errors = np.atleast_1d(result.rmse)
    params = np.atleast_2d(result.params)
    ok = np.atleast_1d(result.converged) & np.isfinite(errors) & np.isfinite(params).all(axis=1)
    order = np.flatnonzero(ok)
    order = order[np.argsort(-errors[order], kind="stable")]

    def rounded(v):
        return float(f"{v:.6g}")

    return {
        "model": result.model.name,
        "series": len(errors),
        "points_per_series": int(result.y.shape[-1]),
        "converged_finite": int(ok.sum()),
        "failed_or_nonfinite": int((~ok).sum()),
        "first_failed_ids": (np.flatnonzero(~ok)[:limit] + 1).tolist(),
        "median_rmse_ok": rounded(np.median(errors[ok])) if ok.any() else None,
        "columns": ["series_1based", "rmse", *result.param_names],
        "largest_rmse_ok": [
            [int(i + 1), rounded(errors[i]), *map(rounded, params[i])] for i in order[:limit]
        ],
    }


def summarize_file(path, *, model, limit=3):
    """Fit a headered, complete numeric CSV/TSV table without emitting its contents."""
    if model not in ("linear", "gaussian", "exponential"):
        raise ValueError("Choose linear, gaussian or exponential")
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 16_000_000:
        raise ValueError("Expected a regular CSV or TSV up to 16 MB")
    with path.open(encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        if not first:
            raise ValueError("Missing header")
        delimiter = "\t" if "\t" in first else ","
        headers = next(csv.reader([first], delimiter=delimiter))
        if not 2 <= len(headers) <= 1001 or not headers[0].strip():
            raise ValueError("Expected x and 1 to 1000 series with headers")
        try:
            float(headers[0])
        except ValueError:
            pass
        else:
            raise ValueError("First header must be text")
        try:
            table = np.loadtxt(f, delimiter=delimiter, comments=None, ndmin=2)
        except ValueError:
            raise ValueError("Expected complete numeric cells") from None
    if table.shape[1] != len(headers) or table.size > 1_000_000 or not np.isfinite(table).all():
        raise ValueError("Check headers and finite values, maximum 1 million numeric cells")
    if np.unique(table[:, 0]).size <= {"linear": 2, "exponential": 3, "gaussian": 4}[model]:
        raise ValueError("Too few distinct x values for this model")
    result = fit(model, table[:, 0], table[:, 1:].T)
    return json.dumps(compact_summary(result, limit=limit), allow_nan=False, separators=(",", ":"))
