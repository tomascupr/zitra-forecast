"""Interactive Hugging Face Space Demo for Zitra 3.5 (100% Pure Apache-2.0).

Supports both:
  - `Zitra-Titan-3.5` (3.56B · 5-architecture Pop-Quiz routing + Linear-Pool Mixture-CDF:
    Zitra-t0-256M, Zitra-Chronos2-120M, Zitra-PatchTST-385M, Zitra-iAmTime-302M,
    Datadog Toto-2.0-2.5B + Zitra-TabIC + Panel-GBDT)
  - `Zitra-Core-3.5`  (256M distilled single-backbone · #1 Compact Open-Weight · 511 MB)

Follows the unified Zitra editorial visual language (pure white canvas, Indigo accent, cool Slate
neutrals, zero rainbow clutter). Works seamlessly with both private staging repos (via `HF_TOKEN`
Space secret) and public release repos.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys
import time

import gradio as gr
from huggingface_hub import snapshot_download
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

try:
    import spaces  # Hugging Face ZeroGPU decorator when deployed on HF Spaces
except ImportError:  # local execution fallback

    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

    spaces = _DummySpaces()

from zitra import build_holiday_covariates

HF_ORG = os.environ.get("ZITRA_HF_ORG", "tomcupr")
MODEL_CHOICES = [
    ("Zitra-Titan-3.5 (3.52B · #1 Zero-Shot fev-bench 85.9% · 5-Backbone Pop-Quiz)", f"{HF_ORG}/Zitra-Titan-3.5"),
    ("Zitra-Core-3.5 (256M · #1 Compact Apache-2.0 · 511 MB)", f"{HF_ORG}/Zitra-Core-3.5"),
]
DEFAULT_REPO = os.environ.get("ZITRA_3_5_REPO", os.environ.get("ZITRA_V4_REPO", f"{HF_ORG}/Zitra-Titan-3.5"))

# Unified Zitra Indigo-to-Slate Palette (zero rainbow clutter)
EXPERT_COLORS = {
    "t0": "#312e81",
    "toto2": "#4338ca",
    "chronos2": "#6366f1",
    "patchtst": "#818cf8",
    "iamtime": "#475569",
    "tabic": "#94a3b8",
    "panel_gbdt": "#64748b",
}

EXPERT_LABELS = {
    "t0": "Zitra-t0-256M-Dyn32K (Patch Decoder · Apache-2.0)",
    "toto2": "Datadog Toto-2.0-2.5B (Patch Transformer · Apache-2.0)",
    "chronos2": "Zitra-Chronos2-120M (T5 Encoder · Apache-2.0)",
    "patchtst": "Zitra-PatchTST-385M (30L Conformer · Apache-2.0)",
    "iamtime": "Zitra-iAmTime-302M (T5 4-MoE · Apache-2.0)",
    "tabic": "Zitra-TabIC (Causal Structural · Apache-2.0)",
    "panel_gbdt": "Zitra Panel-GBDT (Apache-2.0)",
}

COUNTRY_CHOICES = [
    ("Off (No holiday covariates)", "NONE"),
    ("Czechia (CZ)", "CZ"),
    ("Germany: Bavaria / Munich (DE-BY)", "DE-BY"),
    ("Germany: Berlin (DE-BE)", "DE-BE"),
    ("Germany: Hesse / Frankfurt (DE-HE)", "DE-HE"),
    ("Austria (AT)", "AT"),
    ("Hungary (HU)", "HU"),
    ("Romania (RO)", "RO"),
    ("United States (US)", "US"),
    ("United Kingdom (GB)", "GB"),
]


def make_preset(name: str) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    if name == "Grocery Daily Orders (Czech Public Holidays + Weekly Cycle)":
        n = 420
        ts = pd.date_range("2025-10-01", periods=n, freq="D")
        t = np.arange(n)
        dow = np.array([1.10, 0.94, 0.92, 0.98, 1.18, 1.26, 0.86])[t % 7]
        trend = 14500 + 8.5 * t + 950 * np.sin(2 * np.pi * t / 365.0)
        hol = build_holiday_covariates(ts, "CZ")
        hol_mult = 1.0 - 0.38 * hol[0] + 0.24 * hol[1] + 0.08 * hol[2]
        y = np.maximum(500, np.round(trend * dow * hol_mult + rng.normal(0, 320, n)))
        return pd.DataFrame({"timestamp": ts, "value": y})

    if name == "Solar PV Generation (Hourly Diurnal + Cloud Shifts)":
        n = 504
        ts = pd.date_range("2026-06-01", periods=n, freq="h")
        t = np.arange(n)
        hour = t % 24
        sun = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0)) ** 1.4
        cloud_day = np.repeat(rng.uniform(0.55, 1.05, n // 24), 24)
        y = np.maximum(0.0, 95.0 * sun * cloud_day + rng.normal(0, 2.2, n) * (sun > 0))
        return pd.DataFrame({"timestamp": ts, "value": np.round(y, 2)})

    if name == "Fulfillment Center Hourly Pick Volume":
        n = 336
        ts = pd.date_range("2026-10-01", periods=n, freq="h")
        t = np.arange(n)
        h = t % 24
        d = (t // 24) % 7
        intraday = (
            0.15
            + 0.85 * np.exp(-0.5 * ((h - 11.0) / 3.8) ** 2)
            + 0.55 * np.exp(-0.5 * ((h - 18.0) / 2.6) ** 2)
        )
        wk = np.where(d >= 5, 1.18, 1.0)
        y = np.maximum(0, np.round(6200 * intraday * wk + rng.normal(0, 210, n)))
        return pd.DataFrame({"timestamp": ts, "value": y})

    if name == "Cloud CPU Utilization (Regime Shift + Burstiness)":
        n = 480
        ts = pd.date_range("2026-10-15", periods=n, freq="15min")
        t = np.arange(n)
        base = np.where(t < 260, 38.0, 56.0)
        wave = 14.0 * np.sin(2 * np.pi * t / 96.0) + 6.0 * np.sin(2 * np.pi * t / 24.0)
        burst = (rng.random(n) < 0.05) * rng.uniform(10, 22, n)
        y = np.clip(base + wave + burst + rng.normal(0, 2.5, n), 2.0, 99.0)
        return pd.DataFrame({"timestamp": ts, "value": np.round(y, 2)})

    # City Bike Counts (Integer Nonnegative)
    n = 360
    ts = pd.date_range("2026-09-01", periods=n, freq="h")
    t = np.arange(n)
    h = t % 24
    commute = 12 * np.exp(-0.5 * ((h - 8.5) / 1.8) ** 2) + 15 * np.exp(-0.5 * ((h - 17.5) / 2.2) ** 2)
    y = np.clip(np.round(2.5 + commute + rng.normal(0, 2.0, n)), 0, 32)
    return pd.DataFrame({"timestamp": ts, "value": y})


def _load_module_from_dir(pkg_dir: Path, mod_name: str):
    p = str(pkg_dir)
    if p not in sys.path:
        sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(f"zitra_space_{mod_name}", pkg_dir / f"{mod_name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=2)
def get_model(repo_id: str):
    token = os.environ.get("HF_TOKEN") or None
    local_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            token=token,
            ignore_patterns=["assets/*", "*.png", "*.gif", "*.csv"],
            library_name="zitra-forecast",
            library_version="0.3.5",
        )
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    has_core = (local_dir / "zitra_core_3_5_forecaster.py").exists() or (local_dir / "zitra_core_v4_forecaster.py").exists()
    has_titan = (
        (local_dir / "zitra_titan_3_5_forecaster.py").exists()
        or (local_dir / "zitra_v4_forecaster.py").exists()
        or (local_dir / "zitra_v3_forecaster.py").exists()
    )
    if has_core and not has_titan:
        mod_name = "zitra_core_3_5_forecaster" if (local_dir / "zitra_core_3_5_forecaster.py").exists() else "zitra_core_v4_forecaster"
        mod = _load_module_from_dir(local_dir, mod_name)
        return mod.ZitraCoreV4Forecaster.from_pretrained(local_dir, device=device)
    mod_name = "zitra_titan_3_5_forecaster" if (local_dir / "zitra_titan_3_5_forecaster.py").exists() else "zitra_v4_forecaster"
    mod = _load_module_from_dir(local_dir, mod_name)
    return mod.ZitraV4Forecaster.from_pretrained(local_dir, device=device)


@lru_cache(maxsize=1)
def get_stock_t0():
    from t0 import T0Forecaster

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma").to(device).eval()


def _parse_input(preset_name: str, csv_file) -> tuple[pd.DataFrame, str, str]:
    if csv_file is not None:
        df = pd.read_csv(csv_file.name)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise gr.Error("Uploaded CSV must contain at least one numeric target column.")
        val_col = num_cols[-1]
        non_num = [c for c in df.columns if c not in num_cols]
        ts_col = non_num[0] if non_num else None
        if ts_col is not None:
            try:
                ts = pd.to_datetime(df[ts_col])
            except Exception:
                ts = pd.RangeIndex(len(df))
        else:
            ts = pd.RangeIndex(len(df))
        out = pd.DataFrame({"timestamp": ts, "value": df[val_col].astype(float)})
        return out.dropna().reset_index(drop=True), val_col, os.path.basename(csv_file.name)
    return make_preset(preset_name), "value", preset_name


def _serialize_x(seq) -> list:
    vals = list(seq)
    if not vals:
        return []
    first = vals[0]
    if isinstance(first, (pd.Timestamp, np.datetime64)):
        return [pd.Timestamp(v).isoformat() for v in vals]
    if isinstance(first, (np.integer, int)):
        return [int(v) for v in vals]
    if isinstance(first, (np.floating, float)):
        return [float(v) for v in vals]
    return [str(v) for v in vals]


def _extract_quantile(q_arr: np.ndarray, q_levels: list[float], target_q: float) -> np.ndarray:
    idx = int(np.argmin([abs(float(q) - target_q) for q in q_levels]))
    return q_arr[0, 0, :, idx]


def _extract_routing_summary(model) -> dict[str, float] | None:
    w = getattr(model, "last_routing_weights", None)
    if w is None:
        return None
    w_mean = np.asarray(w, dtype=np.float64).mean(axis=0)
    names = getattr(model, "last_routing_names", None)
    if not names or len(names) != len(w_mean):
        base = ["t0", "chronos2", "patchtst", "iamtime", "tabic", "toto2", "panel_gbdt"]
        names = base[: len(w_mean)]
    return {name: float(val) for name, val in zip(names, w_mean) if float(val) >= 1e-4}


@spaces.GPU(duration=90)
def run_demo(
    model_repo: str,
    preset_name: str,
    csv_file,
    country_code: str,
    horizon: int,
    eval_holdout: bool,
    compare_stock_t0: bool,
    show_experts: bool,
    fast_mode: bool = False,
):
    df, val_col, label = _parse_input(preset_name, csv_file)
    h_steps = int(horizon)
    if len(df) < 32:
        raise gr.Error("Need at least 32 observations to generate a forecast.")

    if eval_holdout and len(df) > h_steps + 32:
        hist_df = df.iloc[:-h_steps].reset_index(drop=True)
        truth_df = df.iloc[-h_steps:].reset_index(drop=True)
        future_x = truth_df["timestamp"]
    else:
        hist_df = df
        truth_df = None
        ts = hist_df["timestamp"]
        if pd.api.types.is_datetime64_any_dtype(ts):
            step = ts.iloc[-1] - ts.iloc[-2]
            future_x = pd.date_range(start=ts.iloc[-1] + step, periods=h_steps, freq=step)
        else:
            future_x = np.arange(len(hist_df), len(hist_df) + h_steps)

    ctx = hist_df["value"].to_numpy(dtype=np.float32)

    known_cov = None
    holiday_note = "Off"
    if country_code and country_code != "NONE":
        ts_hist = hist_df["timestamp"]
        if pd.api.types.is_datetime64_any_dtype(ts_hist):
            full_ts = pd.DatetimeIndex(ts_hist).append(pd.DatetimeIndex(future_x))
            known_cov = build_holiday_covariates(full_ts, country_code)[None, :, :]
            n_fut_hol = int(known_cov[0, 0, len(ctx) :].sum())
            holiday_note = f"{country_code} (5 calendar/holiday channels · {n_fut_hol} holiday steps in horizon)"
        else:
            holiday_note = "Ignored (series has no datetime timestamps)"

    repo_id = model_repo or DEFAULT_REPO
    is_core = "core" in repo_id.lower()
    model_short = "Zitra-Core-3.5" if is_core else "Zitra-Titan-3.5"

    t_load0 = time.perf_counter()
    model = get_model(repo_id)
    t_inf0 = time.perf_counter()
    fc = model.forecast(ctx, prediction_length=h_steps, known_covariates=known_cov, fast=bool(fast_mode))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    total_ms = (time.perf_counter() - t_load0) * 1000.0

    q_arr = fc.quantiles.detach().cpu().float().numpy()
    q_levels = list(fc.quantile_levels)
    med = _extract_quantile(q_arr, q_levels, 0.5)
    q10 = _extract_quantile(q_arr, q_levels, 0.1)
    q20 = _extract_quantile(q_arr, q_levels, 0.2)
    q80 = _extract_quantile(q_arr, q_levels, 0.8)
    q90 = _extract_quantile(q_arr, q_levels, 0.9)

    fig = go.Figure()
    hist_view = hist_df.iloc[-min(len(hist_df), max(h_steps * 4, 160)) :]
    hist_x_plot = _serialize_x(hist_view["timestamp"])
    future_x_plot = _serialize_x(future_x)

    fig.add_trace(
        go.Scatter(
            x=hist_x_plot,
            y=hist_view["value"].astype(float).tolist(),
            mode="lines",
            name="Historical Data",
            line=dict(color="#0f172a", width=2.2),
        )
    )

    if known_cov is not None and pd.api.types.is_datetime64_any_dtype(hist_df["timestamp"]):
        fut_hol_flags = known_cov[0, 0, len(ctx) :]
        for idx_h, flag in enumerate(fut_hol_flags):
            if flag > 0.5:
                t_val = pd.Timestamp(future_x.iloc[idx_h] if hasattr(future_x, "iloc") else future_x[idx_h])
                fig.add_vrect(
                    x0=(t_val - pd.Timedelta(hours=10)).isoformat(),
                    x1=(t_val + pd.Timedelta(hours=10)).isoformat(),
                    fillcolor="rgba(67, 56, 202, 0.08)",
                    line_width=0,
                    annotation_text="Holiday",
                    annotation_position="top left",
                    annotation_font_size=9,
                    annotation_font_color="#4338ca",
                )

    fig.add_trace(
        go.Scatter(
            x=future_x_plot + future_x_plot[::-1],
            y=q90.astype(float).tolist() + q10.astype(float).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(67, 56, 202, 0.12)",
            line=dict(color="rgba(255,255,255,0)"),
            name="80% Interval (q10–q90)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_x_plot + future_x_plot[::-1],
            y=q80.astype(float).tolist() + q20.astype(float).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(67, 56, 202, 0.22)",
            line=dict(color="rgba(255,255,255,0)"),
            name="60% Interval (q20–q80)",
            hoverinfo="skip",
        )
    )

    routing_summary = _extract_routing_summary(model)
    expert_medians = getattr(model, "last_expert_medians", None)
    if show_experts and expert_medians and routing_summary:
        for exp_name, exp_med in expert_medians.items():
            if routing_summary.get(exp_name, 0.0) < 0.01:
                continue
            fig.add_trace(
                go.Scatter(
                    x=future_x_plot,
                    y=np.asarray(exp_med)[0, 0].astype(float).tolist(),
                    mode="lines",
                    name=f"Expert: {exp_name}",
                    line=dict(color=EXPERT_COLORS.get(exp_name, "#64748b"), width=1.4, dash="dot"),
                    opacity=0.80,
                )
            )

    fig.add_trace(
        go.Scatter(
            x=future_x_plot,
            y=med.astype(float).tolist(),
            mode="lines",
            name=f"{model_short} (Median)",
            line=dict(color="#4338ca", width=3.0),
        )
    )

    if is_core:
        mode_str = "Fast Single-Pass (256M)" if fast_mode else "Compact Distilled (256M)"
    else:
        mode_str = "Fast Single-Pass (3.56B)" if fast_mode else "Full 5-Backbone Pop-Quiz (3.56B)"
    timing_str = f"{inf_ms:.0f} ms" if abs(total_ms - inf_ms) < 500 else f"{inf_ms:.0f} ms (incl. cold load: {total_ms / 1000:.1f} s)"
    metrics_lines = [
        f"**Model:** {model_short} *(Pure Apache-2.0 · {mode_str})*  ·  **Series:** {label} ({len(ctx)} → {h_steps})  ·  **Holidays:** {holiday_note}  ·  **Inference:** {timing_str}"
    ]

    stock_med = None
    if compare_stock_t0:
        from t0 import TimeSeries, batch_series

        st_model = get_stock_t0()
        device = next(st_model.parameters()).device
        with torch.inference_mode():
            if known_cov is not None:
                ts_in = TimeSeries.from_array(
                    torch.from_numpy(ctx[None, None, :]),
                    future_covariates=torch.from_numpy(known_cov),
                    horizon=h_steps,
                )
                batch = TimeSeries.batch([ts_in]).to(device)
                st_out = st_model.predict(
                    batch,
                    horizon=h_steps,
                    context_length=batch.seq_len - h_steps,
                    quantile_levels=[0.5],
                    trim_leading_missing=True,
                    symmetric_averaging=True,
                    clip_nonnegative=True,
                    snap_integers=True,
                ).quantiles.float()
            else:
                arr, mask, ids = batch_series([torch.from_numpy(ctx[None, :])])
                st_out = st_model.predict(
                    arr.to(device),
                    horizon=h_steps,
                    mask=mask.to(device),
                    group_ids=ids.to(device),
                    quantile_levels=[0.5],
                    trim_leading_missing=True,
                    symmetric_averaging=True,
                    clip_nonnegative=True,
                    snap_integers=True,
                ).quantiles.float()
        stock_med = st_out.reshape(h_steps).detach().cpu().numpy()
        fig.add_trace(
            go.Scatter(
                x=future_x_plot,
                y=stock_med.astype(float).tolist(),
                mode="lines",
                name="Stock t0-gamma (Apache-2.0)",
                line=dict(color="#64748b", width=2.0, dash="dash"),
            )
        )

    if truth_df is not None:
        y_true = truth_df["value"].to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=future_x_plot,
                y=y_true.astype(float).tolist(),
                mode="lines+markers",
                name="Actual Holdout Truth",
                line=dict(color="#0f172a", width=2.0),
                marker=dict(size=4.5, color="#ffffff", line=dict(color="#0f172a", width=1.4)),
            )
        )
        z_mae = float(np.mean(np.abs(y_true - med)))
        z_wape = float(np.sum(np.abs(y_true - med)) / max(np.sum(np.abs(y_true)), 1e-8)) * 100.0
        line = f"**Holdout Error ({h_steps} steps):** {model_short} MAE = **{z_mae:.3f}** · WAPE = **{z_wape:.2f}%**"
        if stock_med is not None:
            s_mae = float(np.mean(np.abs(y_true - stock_med)))
            s_wape = float(np.sum(np.abs(y_true - stock_med)) / max(np.sum(np.abs(y_true)), 1e-8)) * 100.0
            delta = (z_mae / max(s_mae, 1e-8) - 1.0) * 100.0
            line += f"  ·  Stock t0-gamma MAE = {s_mae:.3f} · WAPE = {s_wape:.2f}%  (**{delta:+.1f}% vs Stock**)"
        metrics_lines.append(line)

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=440,
        margin=dict(l=24, r=24, t=42, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Time", showgrid=False, linecolor="#cbd5e1"),
        yaxis=dict(title=val_col, gridcolor="#f1f5f9", zeroline=False),
        hovermode="x unified",
    )

    w_fig = go.Figure()
    if routing_summary:
        items = sorted(routing_summary.items(), key=lambda kv: kv[1], reverse=True)
        keys = [k for k, _ in items]
        names = [EXPERT_LABELS.get(k, k) for k in keys]
        vals = [v * 100.0 for _, v in items]
        colors = [EXPERT_COLORS.get(k, "#64748b") for k in keys]
        w_fig.add_trace(
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )
        title_suffix = " · Covariate Gate Active" if known_cov is not None else ""
        w_fig.update_layout(
            title=f"Live Causal Pop-Quiz Posterior Weights{title_suffix}",
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            height=max(190, 44 * len(keys) + 75),
            margin=dict(l=20, r=55, t=46, b=24),
            xaxis=dict(range=[0, 112], title="Linear-Pool Mixture-CDF Weight (%)", gridcolor="#f1f5f9"),
            yaxis=dict(autorange="reversed"),
        )
    else:
        w_fig.add_annotation(
            text="Zitra-Core-3.5 runs as one distilled 256M backbone (zero routing overhead · 511 MB Pure Apache-2.0).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#312e81"),
        )
        w_fig.update_layout(
            title="Zitra-Core-3.5: Single Distilled 256M Architecture",
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            height=150,
            margin=dict(l=20, r=20, t=42, b=20),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )

    ts_labels = [
        pd.Timestamp(v).strftime("%Y-%m-%d %H:%M") if isinstance(v, (pd.Timestamp, np.datetime64)) else str(v)
        for v in future_x
    ]
    out_df = pd.DataFrame(
        {
            "timestamp": ts_labels,
            "q10": np.round(q10, 4).astype(float).tolist(),
            "median": np.round(med, 4).astype(float).tolist(),
            "q90": np.round(q90, 4).astype(float).tolist(),
        }
    )
    return fig, w_fig, "\n\n".join(metrics_lines), out_df


with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
    title="Zitra 3.5: Accurate Forecasts Out of the Box (Apache-2.0)",
) as demo:
    gr.Markdown(
        """
        # Zitra 3.5: Accurate Forecasts Out of the Box
        **Upload any time series or pick a preset below to get instant forecasts and best-/worst-case ranges. Zero training required, built-in holidays for 240+ countries, Pure Apache-2.0.**

        Choose **Zitra-Titan-3.5** for highest accuracy (#1 zero-shot on fev-bench at 85.9% win rate · #1 Pure Apache-2.0 on fev-bench & TIME · frontier Apache-2.0 on GIFT-Eval) or **Zitra-Core-3.5** for compact single-backbone production speed (256M · 511 MB).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            model_repo = gr.Radio(
                choices=MODEL_CHOICES,
                value=DEFAULT_REPO,
                label="Select Zitra 3.5 Model",
            )
            preset_name = gr.Dropdown(
                choices=[
                    "Grocery Daily Orders (Czech Public Holidays + Weekly Cycle)",
                    "Fulfillment Center Hourly Pick Volume",
                    "Solar PV Generation (Hourly Diurnal + Cloud Shifts)",
                    "Cloud CPU Utilization (Regime Shift + Burstiness)",
                    "City Bike Counts (Integer Nonnegative)",
                ],
                value="Grocery Daily Orders (Czech Public Holidays + Weekly Cycle)",
                label="1-Click Sample Series",
            )
            csv_file = gr.File(label="Or Upload Your Own CSV (timestamp + numeric target)", file_types=[".csv"])
            country_code = gr.Dropdown(
                choices=COUNTRY_CHOICES,
                value="CZ",
                label="Built-In Public Holiday Covariates (Optional)",
            )
            horizon = gr.Slider(minimum=7, maximum=168, step=7, value=28, label="Forecast Horizon (steps)")
            eval_holdout = gr.Checkbox(value=True, label="Hold out last H points to score live accuracy")
            compare_stock_t0 = gr.Checkbox(value=True, label="Overlay Stock t0-gamma (Apache-2.0) baseline")
            show_experts = gr.Checkbox(value=True, label="Show individual Zitra 3.5 expert medians")
            fast_mode = gr.Checkbox(value=False, label="Fast Mode (single-pass prior blend, skips pop-quiz)")
            run_btn = gr.Button("Forecast Now", variant="primary", size="lg")

        with gr.Column(scale=2):
            summary_md = gr.Markdown("Click **Forecast Now** to run live inference.")
            main_plot = gr.Plot(label="Probabilistic Forecast")
            weights_plot = gr.Plot(label="Live Causal Expert Routing Weights")
            with gr.Accordion("Forecast Table (Downloadable Quantiles)", open=False):
                out_table = gr.Dataframe(interactive=False)

    run_btn.click(
        fn=run_demo,
        inputs=[model_repo, preset_name, csv_file, country_code, horizon, eval_holdout, compare_stock_t0, show_experts, fast_mode],
        outputs=[main_plot, weights_plot, summary_md, out_table],
    )

if __name__ == "__main__":
    demo.launch()
