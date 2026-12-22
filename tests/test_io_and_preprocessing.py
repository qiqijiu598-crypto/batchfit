"""Tests for data I/O, ROI slicing, and ALS baseline preprocessing."""

from __future__ import annotations

import json

import numpy as np

import batchfit


def test_load_csv_and_save_results(tmp_path):
    x = np.linspace(-4.0, 4.0, 50)
    y1 = 3.0 * np.exp(-0.5 * ((x - 0.5) / 1.0) ** 2) + 0.2
    y2 = 2.0 * np.exp(-0.5 * ((x + 0.5) / 0.8) ** 2) + 0.1

    csv_in = tmp_path / "spectra.csv"
    data = np.column_stack([x, y1, y2])
    np.savetxt(csv_in, data, delimiter=",", header="x,s1,s2", comments="")

    lx, ly = batchfit.load_csv(csv_in)
    assert lx.shape == (50,)
    assert ly.shape == (2, 50)

    res = batchfit.fit("gaussian", lx, ly)
    csv_out = batchfit.save_results(res, tmp_path / "out.csv")
    json_out = batchfit.save_results(res, tmp_path / "out.json")

    assert csv_out.exists()
    assert json_out.exists()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed) == 2
    assert parsed[0]["r2"] > 0.9999


def test_select_roi_1d_and_batch():
    x = np.linspace(0.0, 10.0, 101)
    y = np.vstack([x * 2.0, x * 3.0])
    xr, yr = batchfit.select_roi(x, y, x_min=2.0, x_max=8.0)
    assert xr.min() >= 2.0
    assert xr.max() <= 8.0
    assert yr.shape == (2, xr.shape[0])


def test_baseline_als_removes_smooth_background():
    x = np.linspace(-5.0, 5.0, 120)
    bg = 0.8 + 0.12 * x
    peak = 4.0 * np.exp(-0.5 * ((x - 0.3) / 0.65) ** 2)
    y_raw = bg + peak

    bg_est = batchfit.baseline_als(y_raw, lam=1e5, p=0.001)
    y_corr = y_raw - bg_est
    res = batchfit.fit("gaussian", x, y_corr)
    assert res.converged
    assert abs(res.params[1] - 0.3) < 0.05
    assert abs(res.params[0] - 4.0) < 0.2


def test_version_matches_release():
    from pathlib import Path

    config = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf8")
    assert f'version = "{batchfit.__version__}"' in config.splitlines()
