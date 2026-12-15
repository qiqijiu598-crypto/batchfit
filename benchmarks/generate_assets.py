"""Generate crisp, real-data SVG showcase figures for README.md (zero extra deps)."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np

import batchfit
from batchfit.models import get_model


def _map_xy(
    xs: np.ndarray,
    ys: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px0: float,
    py0: float,
    pw: float,
    ph: float,
) -> list[tuple[float, float]]:
    sx = px0 + (xs - x_min) / max(x_max - x_min, 1e-12) * pw
    sy = py0 + ph - (ys - y_min) / max(y_max - y_min, 1e-12) * ph
    return list(zip(sx.tolist(), sy.tolist(), strict=True))


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def generate_hero_svg(out_path: Path) -> None:
    rng = np.random.default_rng(42)

    # --- Panel 1: Robust Cauchy vs Standard LS on cosmic-ray spiked peak ---
    x1 = np.linspace(-5.0, 5.0, 85)
    y1_clean = 3.8 * np.exp(-0.5 * ((x1 - 0.4) / 1.0) ** 2) + 0.3
    y1 = y1_clean + rng.normal(0, 0.09, size=x1.shape)
    spike_idx = [18, 42, 64]
    y1[spike_idx] += np.array([3.6, 2.8, 3.2])

    res_ls = batchfit.fit("gaussian", x1, y1)
    res_rob = batchfit.fit("gaussian", x1, y1, loss="cauchy", f_scale=0.3)

    x1_d = np.linspace(-5.0, 5.0, 200)
    y1_ls = res_ls.predict(x1_d)
    y1_rob = res_rob.predict(x1_d)

    # --- Panel 2: Overlapping Double-Gaussian Decomposition ---
    x2 = np.linspace(-6.0, 6.0, 100)
    p1_true = 4.2 * np.exp(-0.5 * ((x2 + 1.4) / 0.85) ** 2)
    p2_true = 2.9 * np.exp(-0.5 * ((x2 - 1.1) / 1.05) ** 2)
    y2 = p1_true + p2_true + 0.25 + rng.normal(0, 0.08, size=x2.shape)
    res_mp = batchfit.fit("gaussian2", x2, y2)

    x2_d = np.linspace(-6.0, 6.0, 220)
    y2_fit = res_mp.predict(x2_d)
    A1, m1, s1, A2, m2, s2, c0 = res_mp.params
    y2_c1 = A1 * np.exp(-0.5 * ((x2_d - m1) / s1) ** 2) + c0
    y2_c2 = A2 * np.exp(-0.5 * ((x2_d - m2) / s2) ** 2) + c0

    # --- Panel 3: Real Live Benchmark (batchfit vs scipy.curve_fit) ---
    bx = np.linspace(-5.0, 5.0, 100)
    bench_rows: list[tuple[int, float, float]] = []
    from scipy.optimize import curve_fit

    def _g(xv: np.ndarray, A: float, mu: float, sig: float, c: float) -> np.ndarray:
        return A * np.exp(-0.5 * ((xv - mu) / sig) ** 2) + c

    # Warmup
    wy = 3.0 * np.exp(-0.5 * (bx[None, :] ** 2)) + rng.normal(0, 0.05, size=(10, 100))
    batchfit.fit("gaussian", bx, wy)

    for b in (500, 2000, 5000):
        amps = rng.uniform(1.5, 5.0, size=(b, 1))
        mus = rng.uniform(-1.5, 1.5, size=(b, 1))
        sigs = rng.uniform(0.5, 1.5, size=(b, 1))
        offs = rng.uniform(0.0, 0.8, size=(b, 1))
        by = amps * np.exp(-0.5 * ((bx[None, :] - mus) / sigs) ** 2) + offs + rng.normal(0, 0.08, size=(b, 100))

        t0 = time.perf_counter()
        batchfit.fit("gaussian", bx, by)
        t_bf = (time.perf_counter() - t0) * 1000.0

        p0_all = get_model("gaussian").guess(bx[None, :], by)
        t0 = time.perf_counter()
        for i in range(b):
            with contextlib.suppress(Exception):
                curve_fit(_g, bx, by[i], p0=p0_all[i], maxfev=400)
        t_sp = (time.perf_counter() - t0) * 1000.0
        bench_rows.append((b, t_bf, t_sp))

    # Build crisp 1140 x 340 3-panel SVG
    w, h = 1140, 340
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        '  <style>',
        '    .bg { fill: #0F172A; }',
        '    .card { fill: #1E293B; stroke: #334155; stroke-width: 1.2; rx: 12; }',
        '    .title { fill: #F8FAFC; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 14px; font-weight: 700; }',
        '    .sub { fill: #94A3B8; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 11px; }',
        '    .axis { stroke: #475569; stroke-width: 1; }',
        '    .grid { stroke: #334155; stroke-width: 0.7; stroke-dasharray: 3,3; }',
        '    .lbl { fill: #CBD5E1; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 11px; }',
        '    .val { fill: #F8FAFC; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; font-weight: 600; }',
        '  </style>',
        "</defs>",
        f'<rect width="{w}" height="{h}" rx="14" class="bg"/>',
    ]

    # ---- Card 1: Robust Outlier Fitting ----
    c1x, c1y, cw, ch = 16, 16, 358, 308
    parts.append(f'<rect x="{c1x}" y="{c1y}" width="{cw}" height="{ch}" rx="12" class="card"/>')
    parts.append(f'<text x="{c1x+16}" y="{c1y+28}" class="title">1. Robust Batched LM (Outlier-Proof)</text>')
    parts.append(f'<text x="{c1x+16}" y="{c1y+45}" class="sub">loss="cauchy" ignores cosmic-ray spikes automatically</text>')

    px0, py0, pw, ph = c1x + 22, c1y + 62, cw - 44, 198
    for frac in (0.25, 0.5, 0.75):
        gy = py0 + ph * frac
        parts.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" class="grid"/>')
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" class="axis"/>')

    ymin1, ymax1 = -0.2, 6.2
    pts_obs1 = _map_xy(x1, y1, -5.0, 5.0, ymin1, ymax1, px0, py0, pw, ph)
    for idx, (px, py) in enumerate(pts_obs1):
        color = "#F59E0B" if idx in spike_idx else "#60A5FA"
        r = 4.2 if idx in spike_idx else 2.2
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" opacity="0.88"/>')

    pts_ls = _map_xy(x1_d, y1_ls, -5.0, 5.0, ymin1, ymax1, px0, py0, pw, ph)
    pts_rob = _map_xy(x1_d, y1_rob, -5.0, 5.0, ymin1, ymax1, px0, py0, pw, ph)
    parts.append(f'<polyline points="{_polyline(pts_ls)}" fill="none" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append(f'<polyline points="{_polyline(pts_rob)}" fill="none" stroke="#34D399" stroke-width="2.6"/>')

    # Legend 1
    ly = c1y + 282
    parts.append(f'<line x1="{px0}" y1="{ly}" x2="{px0+18}" y2="{ly}" stroke="#34D399" stroke-width="2.6"/>')
    parts.append(f'<text x="{px0+23}" y="{ly+4}" class="lbl">Cauchy Robust</text>')
    parts.append(f'<line x1="{px0+120}" y1="{ly}" x2="{px0+138}" y2="{ly}" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{px0+143}" y="{ly+4}" class="lbl">Standard LS</text>')
    parts.append(f'<circle cx="{px0+230}" cy="{ly}" r="3.5" fill="#F59E0B"/>')
    parts.append(f'<text x="{px0+238}" y="{ly+4}" class="lbl">Spikes</text>')

    # ---- Card 2: Multi-Peak Decomposition ----
    c2x = c1x + cw + 17
    parts.append(f'<rect x="{c2x}" y="{c1y}" width="{cw}" height="{ch}" rx="12" class="card"/>')
    parts.append(f'<text x="{c2x+16}" y="{c1y+28}" class="title">2. Auto Multi-Peak Spectroscopy</text>')
    parts.append(f'<text x="{c2x+16}" y="{c1y+45}" class="sub">fit("gaussian2", x, y) — greedy peak guess, R²={res_mp.r2:.5f}</text>')

    px2 = c2x + 22
    for frac in (0.25, 0.5, 0.75):
        gy = py0 + ph * frac
        parts.append(f'<line x1="{px2}" y1="{gy:.1f}" x2="{px2+pw}" y2="{gy:.1f}" class="grid"/>')
    parts.append(f'<rect x="{px2}" y="{py0}" width="{pw}" height="{ph}" fill="none" class="axis"/>')

    ymin2, ymax2 = -0.1, 5.2
    for px, py in _map_xy(x2, y2, -6.0, 6.0, ymin2, ymax2, px2, py0, pw, ph):
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.1" fill="#60A5FA" opacity="0.82"/>')

    pts_c1 = _map_xy(x2_d, y2_c1, -6.0, 6.0, ymin2, ymax2, px2, py0, pw, ph)
    pts_c2 = _map_xy(x2_d, y2_c2, -6.0, 6.0, ymin2, ymax2, px2, py0, pw, ph)
    pts_tot = _map_xy(x2_d, y2_fit, -6.0, 6.0, ymin2, ymax2, px2, py0, pw, ph)
    parts.append(f'<polyline points="{_polyline(pts_c1)}" fill="none" stroke="#C084FC" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<polyline points="{_polyline(pts_c2)}" fill="none" stroke="#FB7185" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<polyline points="{_polyline(pts_tot)}" fill="none" stroke="#38BDF8" stroke-width="2.6"/>')

    parts.append(f'<line x1="{px2}" y1="{ly}" x2="{px2+18}" y2="{ly}" stroke="#38BDF8" stroke-width="2.6"/>')
    parts.append(f'<text x="{px2+23}" y="{ly+4}" class="lbl">Total Fit</text>')
    parts.append(f'<line x1="{px2+92}" y1="{ly}" x2="{px2+110}" y2="{ly}" stroke="#C084FC" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{px2+115}" y="{ly+4}" class="lbl">Peak 1</text>')
    parts.append(f'<line x1="{px2+175}" y1="{ly}" x2="{px2+193}" y2="{ly}" stroke="#FB7185" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{px2+198}" y="{ly+4}" class="lbl">Peak 2</text>')

    # ---- Card 3: Batch Speedup Benchmark ----
    c3x = c2x + cw + 17
    parts.append(f'<rect x="{c3x}" y="{c1y}" width="{cw}" height="{ch}" rx="12" class="card"/>')
    parts.append(f'<text x="{c3x+16}" y="{c1y+28}" class="title">3. Pure NumPy Batch Speedup</text>')
    cps_5k = int(5000 / (bench_rows[-1][1] / 1000.0))
    parts.append(f'<text x="{c3x+16}" y="{c1y+45}" class="sub">Gaussian (100 pts/curve) — {cps_5k:,} curves/sec on CPU</text>')

    max_ms = max(r[2] for r in bench_rows) * 1.18
    bx0 = c3x + 68
    bw = cw - 92
    for i, (b_cnt, t_bf, t_sp) in enumerate(bench_rows):
        row_y = c1y + 78 + i * 64
        parts.append(f'<text x="{c3x+16}" y="{row_y+18}" class="lbl">B={b_cnt:,}</text>')

        w_bf = max(6.0, (t_bf / max_ms) * bw)
        w_sp = max(6.0, (t_sp / max_ms) * bw)
        spd = t_sp / max(t_bf, 1e-9)

        parts.append(f'<rect x="{bx0}" y="{row_y}" width="{w_bf:.1f}" height="16" rx="4" fill="#34D399"/>')
        parts.append(f'<text x="{bx0 + w_bf + 6:.1f}" y="{row_y+12}" class="val">{t_bf:.0f} ms ({spd:.1f}x)</text>')

        parts.append(f'<rect x="{bx0}" y="{row_y+22}" width="{w_sp:.1f}" height="16" rx="4" fill="#64748B"/>')
        parts.append(f'<text x="{bx0 + w_sp + 6:.1f}" y="{row_y+34}" class="sub">{t_sp:.0f} ms</text>')

    parts.append(f'<rect x="{c3x+22}" y="{ly-7}" width="12" height="12" rx="3" fill="#34D399"/>')
    parts.append(f'<text x="{c3x+40}" y="{ly+4}" class="lbl">batchfit (vectorized)</text>')
    parts.append(f'<rect x="{c3x+175}" y="{ly-7}" width="12" height="12" rx="3" fill="#64748B"/>')
    parts.append(f'<text x="{c3x+193}" y="{ly+4}" class="lbl">scipy.curve_fit loop</text>')

    parts.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Generated {out_path} ({len(parts)} elements)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_hero_svg(root / "docs" / "assets" / "hero_showcase.svg")
