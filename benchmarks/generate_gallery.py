"""Generate 4-panel scientific models gallery SVG from real batchfit fits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import batchfit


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


def _poly(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _viridis(v: float) -> str:
    """Compact 5-stop Viridis color interpolation for 2D heatmap."""
    stops = [
        (0.0, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.5, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.0, (253, 231, 37)),
    ]
    v = max(0.0, min(1.0, float(v)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if v <= t1:
            f = (v - t0) / max(t1 - t0, 1e-12)
            r = int(c0[0] + f * (c1[0] - c0[0]))
            g = int(c0[1] + f * (c1[1] - c0[1]))
            b = int(c0[2] + f * (c1[2] - c0[2]))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#fde725"


def generate_models_gallery(out_path: Path) -> None:
    rng = np.random.default_rng(7)

    # 1. ALS Baseline + Pseudo-Voigt XRD Peak
    x1 = np.linspace(-6.0, 6.0, 110)
    bg_true = 0.7 + 0.08 * x1 + 0.03 * (x1**2)
    r = (x1 - 0.6) / 0.85
    y1_raw = bg_true + 4.2 * (0.6 / (1.0 + r * r) + 0.4 * np.exp(-np.log(2.0) * r * r)) + rng.normal(0, 0.06, x1.shape)
    bg_est = batchfit.baseline_als(y1_raw, lam=5e4, p=0.01)
    y1_corr = y1_raw - bg_est
    res_v = batchfit.fit("voigt", x1, y1_corr)

    # 2. Damped Sine + Multi-Start
    x2 = np.linspace(0.0, 8.0, 110)
    y2 = 3.2 * np.exp(-0.35 * x2) * np.sin(2.4 * x2 + 0.4) + 0.1 + rng.normal(0, 0.08, x2.shape)
    res_ds = batchfit.fit("damped_sine", x2, y2, n_starts=8)

    # 3. Michaelis-Menten Enzyme Kinetics
    x3 = np.linspace(0.1, 12.0, 60)
    y3 = 11.5 * x3 / (1.8 + x3) + rng.normal(0, 0.22, x3.shape)
    res_mm = batchfit.fit("michaelis_menten", x3, y3)

    # 4. 2D Gaussian PSF Heatmap
    gx, gy = np.meshgrid(np.linspace(-4.0, 4.0, 18), np.linspace(-4.0, 4.0, 18))
    gz = 5.0 * np.exp(-0.5 * (((gx - 0.5) / 1.1) ** 2 + ((gy + 0.6) / 1.3) ** 2)) + 0.3 + rng.normal(0, 0.1, gx.shape)
    res_2d = batchfit.fit_surface("gaussian2d", gx, gy, gz)

    w, h = 1140, 290
    cw, ch = 266, 258
    gap = 14
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs><style>",
        "  .bg { fill: #0F172A; }",
        "  .card { fill: #1E293B; stroke: #334155; stroke-width: 1.1; }",
        '  .t { fill: #F8FAFC; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 13px; font-weight: 700; }',
        '  .s { fill: #94A3B8; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 10.5px; }',
        "  .ax { stroke: #475569; stroke-width: 1; fill: none; }",
        "</style></defs>",
        f'<rect width="{w}" height="{h}" rx="14" class="bg"/>',
    ]

    def _card_frame(idx: int, title: str, sub: str) -> tuple[float, float, float, float]:
        cx = 16 + idx * (cw + gap)
        cy = 16
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="11" class="card"/>')
        parts.append(f'<text x="{cx+14}" y="{cy+26}" class="t">{title}</text>')
        parts.append(f'<text x="{cx+14}" y="{cy+42}" class="s">{sub}</text>')
        px, py, pw, ph = cx + 16, cy + 56, cw - 32, 184
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" class="ax"/>')
        return px, py, pw, ph

    # Card 1: ALS + Voigt
    px, py, pw, ph = _card_frame(0, "ALS Baseline + Voigt", f"XRD/Raman • R²={res_v.r2:.5f}")
    for xpt, ypt in _map_xy(x1, y1_raw, -6, 6, -0.3, 6.2, px, py, pw, ph):
        parts.append(f'<circle cx="{xpt:.1f}" cy="{ypt:.1f}" r="1.8" fill="#64748B" opacity="0.7"/>')
    parts.append(f'<polyline points="{_poly(_map_xy(x1, bg_est, -6, 6, -0.3, 6.2, px, py, pw, ph))}" fill="none" stroke="#F59E0B" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'<polyline points="{_poly(_map_xy(x1, res_v.y_hat, -6, 6, -0.3, 6.2, px, py, pw, ph))}" fill="none" stroke="#34D399" stroke-width="2.4"/>')

    # Card 2: Damped Sine
    px, py, pw, ph = _card_frame(1, "Damped Sine (Multi-Start)", f"n_starts=8 • R²={res_ds.r2:.5f}")
    for xpt, ypt in _map_xy(x2, y2, 0, 8, -3.0, 3.4, px, py, pw, ph):
        parts.append(f'<circle cx="{xpt:.1f}" cy="{ypt:.1f}" r="1.8" fill="#60A5FA" opacity="0.8"/>')
    x2_d = np.linspace(0, 8, 220)
    parts.append(f'<polyline points="{_poly(_map_xy(x2_d, res_ds.predict(x2_d), 0, 8, -3.0, 3.4, px, py, pw, ph))}" fill="none" stroke="#38BDF8" stroke-width="2.4"/>')

    # Card 3: Michaelis-Menten
    px, py, pw, ph = _card_frame(2, "Michaelis-Menten Kinetics", f"Vmax={res_mm.params[0]:.2f}, Km={res_mm.params[1]:.2f}")
    for xpt, ypt in _map_xy(x3, y3, 0, 12, 0, 11.5, px, py, pw, ph):
        parts.append(f'<circle cx="{xpt:.1f}" cy="{ypt:.1f}" r="2.1" fill="#F472B6" opacity="0.85"/>')
    x3_d = np.linspace(0.1, 12, 180)
    parts.append(f'<polyline points="{_poly(_map_xy(x3_d, res_mm.predict(x3_d), 0, 12, 0, 11.5, px, py, pw, ph))}" fill="none" stroke="#C084FC" stroke-width="2.5"/>')

    # Card 4: 2D Gaussian PSF Heatmap
    px, py, pw, ph = _card_frame(3, "2D Gaussian PSF Surface", f"fit_surface • R²={res_2d.r2:.5f}")
    z_hat = res_2d.z_hat
    zmin, zmax = float(z_hat.min()), float(z_hat.max())
    rows, cols = z_hat.shape
    cell_w = pw / cols
    cell_h = ph / rows
    for r_i in range(rows):
        for c_i in range(cols):
            norm = (z_hat[rows - 1 - r_i, c_i] - zmin) / max(zmax - zmin, 1e-12)
            parts.append(
                f'<rect x="{px + c_i * cell_w:.1f}" y="{py + r_i * cell_h:.1f}" '
                f'width="{cell_w + 0.4:.1f}" height="{cell_h + 0.4:.1f}" fill="{_viridis(norm)}"/>'
            )
    # Crosshair at fitted (x0, y0)
    cx_p = px + (res_2d.params[1] + 4.0) / 8.0 * pw
    cy_p = py + ph - (res_2d.params[2] + 4.0) / 8.0 * ph
    parts.append(f'<circle cx="{cx_p:.1f}" cy="{cy_p:.1f}" r="5" fill="none" stroke="#FFFFFF" stroke-width="1.8"/>')

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Generated {out_path} ({len(parts)} elements)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_models_gallery(root / "docs" / "assets" / "models_gallery.svg")
