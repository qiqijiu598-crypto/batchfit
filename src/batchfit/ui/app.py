"""batchfit Interactive Curve Fitting Tool (MATLAB cftool-style Streamlit UI).

Launch via CLI:
    batchfit ui
or directly:
    streamlit run src/batchfit/ui/app.py
"""

from __future__ import annotations

import contextlib
import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import batchfit
from batchfit.models import CustomModel, get_model, list_models

st.set_page_config(
    page_title="batchfit — Curve Fitting Tool",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def _make_demo_dataset(name: str) -> tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(42)
    if name == "Single Gaussian Peak (Noisy)":
        x = np.linspace(-5.0, 5.0, 120)
        y = 3.5 * np.exp(-0.5 * ((x - 0.8) / 1.1) ** 2) + 0.4 + rng.normal(0, 0.12, size=x.shape)
        return x, y, "gaussian"
    if name == "Single Pseudo-Voigt XRD Peak":
        x = np.linspace(-6.0, 6.0, 140)
        r = (x - 0.5) / 0.8
        y = 4.0 * (0.6 * (1.0 / (1.0 + r * r)) + 0.4 * np.exp(-np.log(2.0) * r * r)) + 0.25
        y += rng.normal(0, 0.08, size=x.shape)
        return x, y, "voigt"
    if name == "Overlapping Double Gaussian Spectrum":
        x = np.linspace(-6.0, 6.0, 150)
        y = (
            4.2 * np.exp(-0.5 * ((x + 1.4) / 0.85) ** 2)
            + 2.8 * np.exp(-0.5 * ((x - 1.2) / 1.0) ** 2)
            + 0.3
            + rng.normal(0, 0.08, size=x.shape)
        )
        return x, y, "gaussian2"
    if name == "Single Exponential Decay":
        x = np.linspace(0.0, 6.0, 100)
        y = 4.2 * np.exp(-0.75 * x) + 0.5 + rng.normal(0, 0.08, size=x.shape)
        return x, y, "exponential"
    if name == "Single Dose-Response Sigmoid":
        x = np.linspace(-6.0, 6.0, 90)
        y = 10.0 / (1.0 + np.exp(-1.4 * (x - 0.5))) + 1.2 + rng.normal(0, 0.25, size=x.shape)
        return x, y, "logistic"
    if name == "Batch: 1,000 Gaussian Spectra":
        b, n = 1000, 100
        x = np.linspace(-5.0, 5.0, n)
        amps = rng.uniform(1.5, 5.0, size=(b, 1))
        mus = rng.uniform(-1.8, 1.8, size=(b, 1))
        sigs = rng.uniform(0.5, 1.5, size=(b, 1))
        offs = rng.uniform(0.0, 0.8, size=(b, 1))
        y = amps * np.exp(-0.5 * ((x[None, :] - mus) / sigs) ** 2) + offs
        y += rng.normal(0, 0.08, size=y.shape)
        return x, y, "gaussian"
    # Batch: 2,000 Fluorescence Decay Curves
    b, n = 2000, 80
    x = np.linspace(0.0, 5.0, n)
    a = rng.uniform(2.0, 6.0, size=(b, 1))
    k = rng.uniform(-1.8, -0.3, size=(b, 1))
    c = rng.uniform(0.1, 0.6, size=(b, 1))
    y = a * np.exp(k * x[None, :]) + c + rng.normal(0, 0.06, size=(b, n))
    return x, y, "exponential"


def _parse_uploaded_csv(file_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(io.BytesIO(file_bytes))
    num_df = df.select_dtypes(include=[np.number]).dropna(how="all")
    if num_df.shape[1] < 2:
        raise ValueError("CSV must contain at least 2 numeric columns (first column = x, remaining = y).")
    arr = num_df.to_numpy(dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1] if arr.shape[1] == 2 else arr[:, 1:].T  # (B, N)
    return x, y


def _parse_pasted_xy(text: str) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in line.replace(",", " ").replace("\t", " ").split() if p]
        rows.append([float(p) for p in parts])
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Paste at least two columns of numbers: x y [y2 y3 ...]")
    x = arr[:, 0]
    y = arr[:, 1] if arr.shape[1] == 2 else arr[:, 1:].T
    return x, y


def _plot_curve_and_residuals(
    x: np.ndarray,
    y: np.ndarray,
    x_dense: np.ndarray,
    y_dense: np.ndarray,
    residuals: np.ndarray,
    title: str,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
        subplot_titles=(title, "Residuals (y - ŷ)"),
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name="Data",
            marker={"size": 6, "color": "#2563EB", "opacity": 0.78},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_dense,
            y=y_dense,
            mode="lines",
            name="Fit",
            line={"color": "#DC2626", "width": 2.5},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=residuals,
            mode="markers+lines",
            name="Residual",
            marker={"size": 5, "color": "#059669"},
            line={"color": "rgba(5, 150, 105, 0.35)", "width": 1},
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#6B7280", line_width=1, row=2, col=1)
    fig.update_layout(
        height=540,
        margin={"l": 40, "r": 20, "t": 45, "b": 35},
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(title_text="x", row=2, col=1)
    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_yaxes(title_text="Residual", row=2, col=1)
    return fig


def main() -> None:
    st.title("📈 batchfit — Interactive Curve Fitting & Batch LM Engine")
    st.caption(
        "Open-source MATLAB `cftool` alternative powered by vectorized batched Levenberg-Marquardt."
    )

    # ---- Sidebar: Data Input ----
    st.sidebar.header("1. Data Source")
    source_mode = st.sidebar.radio(
        "Input mode",
        ["Built-in Demo", "Upload CSV", "Paste X, Y"],
        horizontal=True,
    )

    x: np.ndarray | None = None
    y: np.ndarray | None = None
    recommended_model = "gaussian"
    data_source_name = "data.csv"

    if source_mode == "Built-in Demo":
        demo_choice = st.sidebar.selectbox(
            "Dataset",
            [
                "Single Gaussian Peak (Noisy)",
                "Single Pseudo-Voigt XRD Peak",
                "Overlapping Double Gaussian Spectrum",
                "Single Exponential Decay",
                "Single Dose-Response Sigmoid",
                "Batch: 1,000 Gaussian Spectra",
                "Batch: 2,000 Fluorescence Decay Curves",
            ],
        )
        x, y, recommended_model = _make_demo_dataset(demo_choice)
        data_source_name = demo_choice.lower().replace(" ", "_").replace(":", "") + ".csv"
    elif source_mode == "Upload CSV":
        uploaded = st.sidebar.file_uploader("Upload CSV (col 0 = x, col 1..B = y)", type=["csv", "txt"])
        if uploaded is not None:
            try:
                x, y = _parse_uploaded_csv(uploaded.getvalue())
                data_source_name = uploaded.name
            except Exception as exc:
                st.sidebar.error(f"Failed to parse CSV: {exc}")
                st.stop()
        else:
            st.info("Upload a CSV file in the sidebar (or switch to Built-in Demo to explore immediately).")
            st.stop()
    else:
        default_paste = "0 1.05\n1 2.10\n2 4.02\n3 7.85\n4 15.9\n5 32.1"
        pasted = st.sidebar.text_area("Paste columns (x y [y2 ...])", value=default_paste, height=140)
        try:
            x, y = _parse_pasted_xy(pasted)
            data_source_name = "pasted_data.csv"
        except Exception as exc:
            st.sidebar.error(f"Invalid pasted data: {exc}")
            st.stop()

    assert x is not None and y is not None
    is_batch = y.ndim == 2
    n_curves = y.shape[0] if is_batch else 1
    n_points = x.shape[0]
    st.sidebar.success(
        f"Loaded **{'Batch' if is_batch else 'Single Curve'}**: {n_curves:,} curve(s) × {n_points} pts"
    )

    with st.sidebar.expander("Preprocess (ROI / ALS Baseline)"):
        x_lo_all, x_hi_all = float(np.nanmin(x)), float(np.nanmax(x))
        roi_min, roi_max = st.slider(
            "X range (ROI)",
            min_value=x_lo_all,
            max_value=x_hi_all,
            value=(x_lo_all, x_hi_all),
        )
        if roi_min > x_lo_all or roi_max < x_hi_all:
            x, y = batchfit.select_roi(x, y, x_min=roi_min, x_max=roi_max)
        apply_als = st.checkbox("Subtract ALS baseline (Raman/XRD)", value=False)
        if apply_als:
            y = y - batchfit.baseline_als(y, lam=1e5, p=0.01)

    # ---- Sidebar: Model Selection ----
    st.sidebar.header("2. Model")
    builtin_names = list_models()
    model_options = builtin_names + ["Custom Equation"]
    default_idx = builtin_names.index(recommended_model) if recommended_model in builtin_names else 0
    selected_model_name = st.sidebar.selectbox("Model family", model_options, index=default_idx)

    if selected_model_name == "Custom Equation":
        expr = st.sidebar.text_input("Expression (use `x` as variable)", value="a * exp(-b * x) + c")
        try:
            model = CustomModel.from_expression(expr)
            st.sidebar.caption(f"Detected parameters: `{', '.join(model.param_names)}`")
        except Exception as exc:
            st.sidebar.error(f"Invalid equation: {exc}")
            st.stop()
    else:
        model = get_model(selected_model_name)
        st.sidebar.latex(model.formula.replace("*", r"\cdot "))

    # ---- Sidebar: Fit Options ----
    st.sidebar.header("3. Solver Options")
    use_manual_p0 = st.sidebar.checkbox("Override initial guess (p0)", value=False)
    p0_override = None
    if use_manual_p0:
        p0_vals = []
        cols = st.sidebar.columns(2)
        for i, pname in enumerate(model.param_names):
            val = cols[i % 2].number_input(f"p0[{pname}]", value=1.0, format="%.4f")
            p0_vals.append(val)
        p0_override = np.asarray(p0_vals, dtype=np.float64)

    use_bounds = st.sidebar.checkbox("Enable parameter bounds", value=False)
    bounds_val = None
    if use_bounds:
        lows, highs = [], []
        for pname in model.param_names:
            c1, c2 = st.sidebar.columns(2)
            lo = c1.number_input(f"{pname} min", value=-1e6, format="%.4g")
            hi = c2.number_input(f"{pname} max", value=1e6, format="%.4g")
            lows.append(lo)
            highs.append(hi)
        bounds_val = (np.asarray(lows, dtype=np.float64), np.asarray(highs, dtype=np.float64))

    with st.sidebar.expander("Advanced LM / Robust / Multi-Start"):
        loss_fn = st.selectbox("Loss function", ["linear", "cauchy", "huber", "soft_l1"], index=0)
        f_scale = st.number_input("Robust f_scale", value=0.5, min_value=1e-4, format="%.3f")
        n_starts = st.slider("Multi-start restarts (n_starts)", 1, 16, 1)
        max_iter = st.slider("Max iterations", 10, 500, 100, step=10)
        ftol_exp = st.slider("Tolerance (10^k)", -12, -4, -8)
        ftol = 10.0 ** ftol_exp
        damping_init = st.select_slider("Initial damping λ₀", options=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1], value=1e-3)

    # ---- Run Fit ----
    t0 = time.perf_counter()
    try:
        result = batchfit.fit(
            model,
            x,
            y,
            p0=p0_override,
            bounds=bounds_val,
            loss=loss_fn,
            f_scale=f_scale,
            n_starts=n_starts,
            max_iter=max_iter,
            ftol=ftol,
            xtol=ftol,
            gtol=ftol,
            damping_init=damping_init,
        )
    except Exception as exc:
        st.error(f"Fitting failed: {exc}")
        st.stop()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # ---- Top KPI Bar ----
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Solve Time", f"{elapsed_ms:.2f} ms")
    throughput = n_curves / max(elapsed_ms / 1000.0, 1e-9)
    k2.metric("Throughput", f"{throughput:,.0f} curves/s")
    if is_batch:
        conv_pct = 100.0 * float(np.mean(result.converged))
        k3.metric("Converged", f"{conv_pct:.1f}%")
        k4.metric("Median R²", f"{float(np.nanmedian(result.r2)):.5f}")
        k5.metric("Median RMSE", f"{float(np.nanmedian(result.rmse)):.4g}")
    else:
        k3.metric("Status", "Converged" if result.converged else "Max Iter")
        k4.metric("R²", f"{result.r2:.6f}")
        k5.metric("RMSE", f"{result.rmse:.4g}")

    # ---- Main Tabs ----
    tab_plot, tab_table, tab_cmp, tab_code, tab_surface, tab_bench = st.tabs(
        [
            "📊 Curve & Residuals",
            "📋 Parameters & GoF",
            "🏆 Auto Compare",
            "💻 Generate Code",
            "🌐 2D Surface Fit",
            "⚡ Batch Benchmark",
        ]
    )

    with tab_plot:
        curve_idx = 0
        if is_batch:
            c_sel, c_btn1, c_btn2 = st.columns([3, 1, 1])
            if "inspect_idx" not in st.session_state or st.session_state.inspect_idx >= n_curves:
                st.session_state.inspect_idx = 0
            if c_btn1.button("Inspect Worst R²"):
                st.session_state.inspect_idx = int(np.nanargmin(result.r2))
            if c_btn2.button("Inspect Median R²"):
                order = np.argsort(result.r2)
                st.session_state.inspect_idx = int(order[len(order) // 2])
            curve_idx = c_sel.slider(
                "Inspect curve index",
                min_value=0,
                max_value=n_curves - 1,
                value=st.session_state.inspect_idx,
            )
            st.session_state.inspect_idx = curve_idx

        x_dense = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 300)
        y_dense_all = result.predict(x_dense)
        if is_batch:
            y_obs = y[curve_idx]
            y_dense = y_dense_all[curve_idx]
            res_obs = result.residuals[curve_idx]
            r2_i = float(result.r2[curve_idx])
            title = f"Curve #{curve_idx} — {model.name} (R² = {r2_i:.5f})"
        else:
            y_obs = y
            y_dense = y_dense_all
            res_obs = result.residuals
            title = f"{model.name} Fit (R² = {result.r2:.6f})"

        fig = _plot_curve_and_residuals(x, y_obs, x_dense, y_dense, res_obs, title)
        st.plotly_chart(fig, use_container_width=True)

        if is_batch:
            st.subheader("Batch Diagnostics")
            bc1, bc2 = st.columns(2)
            r2_fig = go.Figure(
                go.Histogram(x=result.r2, nbinsx=40, marker_color="#2563EB")
            )
            r2_fig.update_layout(
                title="R² Distribution Across Batch",
                xaxis_title="R²",
                yaxis_title="Count",
                height=300,
                template="plotly_white",
            )
            bc1.plotly_chart(r2_fig, use_container_width=True)

            param_to_plot = bc2.selectbox("Parameter distribution", list(model.param_names))
            p_idx = list(model.param_names).index(param_to_plot)
            p_fig = go.Figure(
                go.Histogram(x=result.params[:, p_idx], nbinsx=40, marker_color="#7C3AED")
            )
            p_fig.update_layout(
                title=f"Fitted `{param_to_plot}` Distribution",
                xaxis_title=param_to_plot,
                yaxis_title="Count",
                height=300,
                template="plotly_white",
            )
            bc2.plotly_chart(p_fig, use_container_width=True)

    with tab_table:
        if not is_batch:
            rows = []
            for j, pname in enumerate(model.param_names):
                rows.append(
                    {
                        "Parameter": pname,
                        "Value": result.params[j],
                        "± Std Error": result.perr[j],
                        "95% CI Low": result.ci95[j, 0],
                        "95% CI High": result.ci95[j, 1],
                    }
                )
            st.subheader("Fitted Parameters")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.subheader("Goodness of Fit")
            gof_df = pd.DataFrame(
                [
                    {"Metric": "R²", "Value": result.r2},
                    {"Metric": "Adjusted R²", "Value": result.adj_r2},
                    {"Metric": "RMSE", "Value": result.rmse},
                    {"Metric": "MAE", "Value": result.mae},
                    {"Metric": "RSS", "Value": result.rss},
                    {"Metric": "AIC", "Value": result.aic},
                    {"Metric": "BIC", "Value": result.bic},
                    {"Metric": "Iterations", "Value": result.n_iter},
                ]
            )
            st.dataframe(gof_df, use_container_width=True, hide_index=True)
        else:
            st.subheader(f"Batch Fit Table ({n_curves:,} curves)")
            df_out = result.to_dataframe()
            st.dataframe(df_out, use_container_width=True, height=420)
            csv_bytes = df_out.to_csv(index_label="curve_index").encode("utf-8")
            st.download_button(
                "⬇️ Download Results as CSV",
                data=csv_bytes,
                file_name=f"batchfit_{model.name}_results.csv",
                mime="text/csv",
            )

    with tab_cmp:
        st.subheader("Automatic Model Selection (`batchfit.compare`)")
        st.caption("Fit multiple candidate models and rank them by BIC, AIC, RMSE, or Adjusted R².")
        cmp_crit = st.selectbox("Ranking criterion", ["bic", "aic", "rmse", "adj_r2"], index=0)
        default_cands = ["linear", "poly2", "poly3", "exponential", "gaussian", "lorentzian", "voigt", "logistic"]
        cand_models = st.multiselect("Candidate models", list_models(), default=default_cands)
        if st.button("🏆 Compare Selected Models", type="primary") and cand_models:
            y_cmp = y[0] if is_batch else y
            cmp_res = batchfit.compare(x, y_cmp, models=cand_models, criterion=cmp_crit, loss=loss_fn, f_scale=f_scale)
            st.success(f"Best model by **{cmp_crit.upper()}**: `{cmp_res.best.model.name}` ({cmp_res.best.model.formula})")
            st.code(cmp_res.summary(), language="text")

    with tab_code:
        st.subheader("Reproducible Python Script")
        st.caption("Copy or download this standalone script to reproduce the exact fit in your pipeline.")
        code_str = result.to_code(data_source=data_source_name)
        st.code(code_str, language="python")
        st.download_button(
            "⬇️ Download Python Script (.py)",
            data=code_str.encode("utf-8"),
            file_name=f"fit_{model.name}.py",
            mime="text/x-python",
        )

    with tab_bench:
        st.subheader("Vectorized Batched LM vs Sequential Loop")
        st.caption("Measure the live speedup of `batchfit` on your machine.")
        b_count = st.slider("Number of curves (B)", 200, 5000, 1000, step=200)
        if st.button("🚀 Run Live Benchmark", type="primary"):
            rng = np.random.default_rng(0)
            bx = np.linspace(-5.0, 5.0, 100)
            amps = rng.uniform(2.0, 5.0, size=(b_count, 1))
            mus = rng.uniform(-1.5, 1.5, size=(b_count, 1))
            sigs = rng.uniform(0.6, 1.4, size=(b_count, 1))
            offs = rng.uniform(0.1, 0.5, size=(b_count, 1))
            by = amps * np.exp(-0.5 * ((bx[None, :] - mus) / sigs) ** 2) + offs + rng.normal(0, 0.08, size=(b_count, 100))

            t_start = time.perf_counter()
            res_batch = batchfit.fit("gaussian", bx, by)
            t_batch = time.perf_counter() - t_start

            # Compare against scipy.optimize.curve_fit if installed, else single-curve loop
            try:
                from scipy.optimize import curve_fit

                def _g(xv: np.ndarray, A: float, mu: float, sig: float, c: float) -> np.ndarray:
                    return A * np.exp(-0.5 * ((xv - mu) / sig) ** 2) + c

                p0_all = get_model("gaussian").guess(bx[None, :], by)
                t_start = time.perf_counter()
                for i in range(b_count):
                    with contextlib.suppress(Exception):
                        curve_fit(_g, bx, by[i], p0=p0_all[i], maxfev=400)
                t_seq = time.perf_counter() - t_start
                baseline_label = "scipy.optimize.curve_fit loop"
            except ImportError:
                t_start = time.perf_counter()
                for i in range(b_count):
                    batchfit.fit("gaussian", bx, by[i])
                t_seq = time.perf_counter() - t_start
                baseline_label = "Sequential single-curve loop"

            speedup = t_seq / max(t_batch, 1e-9)
            c1, c2, c3 = st.columns(3)
            c1.metric("batchfit (vectorized)", f"{t_batch * 1000:.1f} ms")
            c2.metric(baseline_label, f"{t_seq * 1000:.1f} ms")
            c3.metric("Speedup", f"{speedup:.1f}x faster")
            st.caption(f"batchfit convergence: {100.0 * float(np.mean(res_batch.converged)):.1f}% | Median R²: {float(np.median(res_batch.r2)):.5f}")

    with tab_surface:
        st.subheader("2D Surface Fitting (`batchfit.fit_surface`)")
        st.caption("Fit 2D surfaces `z = f(x, y)` (or batches of 2D PSF/laser spot images).")
        s_model = st.selectbox("2D Surface Model", ["gaussian2d", "poly2d", "plane2d"], index=0)
        rng2d = np.random.default_rng(7)
        gx, gy = np.meshgrid(np.linspace(-4.0, 4.0, 35), np.linspace(-4.0, 4.0, 35))
        if s_model == "gaussian2d":
            gz = 5.0 * np.exp(-0.5 * (((gx - 0.6) / 1.1) ** 2 + ((gy + 0.8) / 1.4) ** 2)) + 0.4
        elif s_model == "poly2d":
            gz = 1.0 + 0.5 * gx - 0.3 * gy + 0.2 * gx**2 - 0.15 * gx * gy + 0.25 * gy**2
        else:
            gz = 1.2 * gx - 0.7 * gy + 2.0
        gz_noisy = gz + rng2d.normal(0, 0.12, size=gz.shape)

        t_s0 = time.perf_counter()
        s_res = batchfit.fit_surface(s_model, gx, gy, gz_noisy)
        t_s_ms = (time.perf_counter() - t_s0) * 1000.0

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("2D Solve Time", f"{t_s_ms:.2f} ms")
        sc2.metric("R²", f"{s_res.r2:.6f}")
        sc3.metric("RMSE", f"{s_res.rmse:.4g}")

        surf_fig = go.Figure(
            data=[
                go.Surface(x=gx, y=gy, z=s_res.z_hat, colorscale="Viridis", opacity=0.88, name="Fit"),
                go.Scatter3d(
                    x=gx.ravel()[::4],
                    y=gy.ravel()[::4],
                    z=gz_noisy.ravel()[::4],
                    mode="markers",
                    marker={"size": 2.5, "color": "#DC2626"},
                    name="Sampled Data",
                ),
            ]
        )
        surf_fig.update_layout(height=480, margin={"l": 0, "r": 0, "t": 30, "b": 0})
        st.plotly_chart(surf_fig, use_container_width=True)
        st.code(s_res.summary(), language="text")


if __name__ == "__main__":
    main()
