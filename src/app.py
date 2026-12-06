"""AeroErgo Live OHS Biomechanical Telemetry & Ergonomic Decision Support Cockpit."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.cockpit_engine import (
    DATASET_SPECS,
    InferenceResult,
    LoadedModelBundle,
    ReplayDataset,
    apply_perturbations,
    build_shift_ledger_df,
    compute_risk_time_summary,
    compute_window_biomechanics,
    evaluate_subject_batch,
    export_audit_csv,
    export_audit_json,
    extract_incidents_df,
    get_ohs_action,
    infer_single_window,
    load_engine_models,
    load_test_replay,
    load_validated_artifacts,
    parse_uploaded_stream,
)
from src.xai.ergonomics import RISK_MAP, RISK_TIER_NAMES

st.set_page_config(
    page_title="AeroErgo OHS Telemetry Cockpit",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Swiss Industrial / Avionic Precision Styling (Zero emojis, Zero neon)
# ---------------------------------------------------------------------------
TIER_HEX: Dict[int, str] = {
    0: "#15803D",  # LOW
    1: "#B45309",  # MODERATE
    2: "#B91C1C",  # HIGH
}
TIER_BG: Dict[int, str] = {
    0: "#F0FDF4",
    1: "#FFFBEB",
    2: "#FEF2F2",
}
TIER_SHORT: Dict[int, str] = {
    0: "LOW",
    1: "MODERATE",
    2: "HIGH",
}
PLOTLY_LAYOUT_BASE: Dict[str, Any] = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="IBM Plex Sans, -apple-system, BlinkMacSystemFont, sans-serif", color="#0F172A", size=12),
    margin=dict(l=48, r=32, t=58, b=42),
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
    background-color: #F8FAFC;
}

.stApp {
    background-color: #F8FAFC;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

.block-container {
    padding-top: 2.6rem;
    padding-bottom: 1.5rem;
    max-width: 1520px;
}

.aero-header {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #1D4ED8;
    border-radius: 4px;
    padding: 10px 16px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}

.aero-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #0F172A;
}

.aero-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    color: #475569;
    font-variant-numeric: tabular-nums;
}

.aero-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 3px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    border: 1px solid transparent;
}

.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    padding: 10px 12px;
    height: 100%;
}

.kpi-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    margin-bottom: 4px;
}

.kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 18px;
    font-weight: 600;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}

.kpi-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #475569;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
}

.alert-strip {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    padding: 8px 14px;
    margin-bottom: 10px;
    font-size: 13px;
    color: #0F172A;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid #E2E8F0;
}

.stTabs [data-baseweb="tab"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-bottom: none;
    border-radius: 4px 4px 0 0;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
}

.stTabs [aria-selected="true"] {
    color: #1D4ED8;
    border-top: 2px solid #1D4ED8;
    background-color: #FFFFFF;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders (with clean resource release on dataset switch)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading held-out test replay...", max_entries=2)
def _cached_replay(dataset_key: str) -> ReplayDataset:
    gc.collect()
    return load_test_replay(dataset_key)


@st.cache_resource(show_spinner="Loading saved edge & classical models...", max_entries=3)
def _cached_models(dataset_key: str, pamap2_dl_variant: str) -> Dict[str, LoadedModelBundle]:
    return load_engine_models(dataset_key, pamap2_dl_variant=pamap2_dl_variant)


@st.cache_data(show_spinner=False, max_entries=1)
def _cached_artifacts() -> Dict[str, pd.DataFrame]:
    return load_validated_artifacts()


def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "is_playing": False,
        "stream_idx": 0,
        "window_slider": 0,
        "manual_nav": False,
        "shift_history": {},   # Dict[int, Dict[str, Any]] keyed by window_idx
        "stream_context": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _on_slider_change() -> None:
    st.session_state["stream_idx"] = int(st.session_state["window_slider"])
    st.session_state["manual_nav"] = True


def _toggle_play() -> None:
    st.session_state["is_playing"] = not st.session_state["is_playing"]
    st.session_state["manual_nav"] = True


def _step_forward(max_idx: int) -> None:
    st.session_state["is_playing"] = False
    st.session_state["stream_idx"] = min(int(st.session_state["stream_idx"]) + 1, max_idx)
    st.session_state["manual_nav"] = True


def _reset_stream() -> None:
    st.session_state["is_playing"] = False
    st.session_state["stream_idx"] = 0
    st.session_state["shift_history"] = {}
    st.session_state["manual_nav"] = True


def _record_step(
    dataset_key: str,
    window_idx: int,
    step_sec: float,
    subject_id: int,
    primary_res: InferenceResult,
    y_true_val: Optional[int],
    biomech: Dict[str, float],
    conf_threshold: float,
) -> None:
    uncertain = primary_res.confidence < conf_threshold
    action = get_ohs_action(
        primary_res.risk_tier,
        primary_res.confidence,
        conf_threshold,
        biomech["peak_dyn_load_ms2"],
    )
    true_label = None
    true_reba = None
    if y_true_val is not None:
        true_label = DATASET_SPECS[dataset_key]["class_names"].get(int(y_true_val), str(y_true_val))
        true_reba = int(RISK_MAP[dataset_key][int(y_true_val)][1])

    hist: Dict[int, Dict[str, Any]] = st.session_state["shift_history"]
    hist[int(window_idx)] = {
        "step_idx": int(window_idx),
        "window_idx": int(window_idx),
        "time_sec": round(int(window_idx) * step_sec, 2),
        "subject": int(subject_id),
        "pred_label": primary_res.pred_label,
        "true_label": true_label,
        "confidence": round(primary_res.confidence, 4),
        "uncertain": bool(uncertain),
        "pred_reba": int(primary_res.reba_score),
        "true_reba": true_reba,
        "risk_tier": int(primary_res.risk_tier),
        "risk_tier_name": primary_res.risk_tier_name,
        "mean_dyn_ms2": round(biomech["mean_dyn_load_ms2"], 3),
        "peak_dyn_ms2": round(biomech["peak_dyn_load_ms2"], 3),
        "e2e_ms": round(primary_res.e2e_ms, 4),
        "action": action,
    }


def _populate_full_subject(
    dataset_key: str,
    bundle: LoadedModelBundle,
    X_subj: np.ndarray,
    y_subj: Optional[np.ndarray],
    subject_id: int,
    step_sec: float,
    conf_threshold: float,
) -> None:
    preds, confs = evaluate_subject_batch(bundle, X_subj, dataset_key)
    class_names = DATASET_SPECS[dataset_key]["class_names"]
    new_hist: Dict[int, Dict[str, Any]] = {}
    for w_idx in range(len(X_subj)):
        pred_cls = int(preds[w_idx])
        conf = float(confs[w_idx])
        tier, reba = RISK_MAP[dataset_key][pred_cls]
        tier_name = RISK_TIER_NAMES[tier]
        bio = compute_window_biomechanics(X_subj[w_idx], dataset_key)
        uncertain = conf < conf_threshold
        action = get_ohs_action(tier, conf, conf_threshold, bio["peak_dyn_load_ms2"])
        true_lbl = class_names.get(int(y_subj[w_idx])) if y_subj is not None else None
        true_reba = int(RISK_MAP[dataset_key][int(y_subj[w_idx])][1]) if y_subj is not None else None
        new_hist[w_idx] = {
            "step_idx": w_idx,
            "window_idx": w_idx,
            "time_sec": round(w_idx * step_sec, 2),
            "subject": int(subject_id),
            "pred_label": class_names.get(pred_cls, f"Class {pred_cls}"),
            "true_label": true_lbl,
            "confidence": round(conf, 4),
            "uncertain": bool(uncertain),
            "pred_reba": int(reba),
            "true_reba": true_reba,
            "risk_tier": int(tier),
            "risk_tier_name": tier_name,
            "mean_dyn_ms2": round(bio["mean_dyn_load_ms2"], 3),
            "peak_dyn_ms2": round(bio["peak_dyn_load_ms2"], 3),
            "e2e_ms": np.nan,
            "action": action,
        }
    st.session_state["shift_history"] = new_hist


def _render_kpi_card(label: str, value: str, sub: str, accent_hex: str = "#0F172A", bg_hex: str = "#FFFFFF") -> str:
    return (
        f"<div class='kpi-card' style='background-color:{bg_hex};'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value' style='color:{accent_hex};'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>"
        f"</div>"
    )


def _plot_oscilloscope(X_win_raw: np.ndarray, dataset_key: str, hz: int) -> go.Figure:
    spec = DATASET_SPECS[dataset_key]
    acc_cols = spec["acc_cols"]
    acc_scale = float(spec["acc_to_ms2"])
    t_ax = np.arange(X_win_raw.shape[0], dtype=np.float64) / float(hz)

    acc_ms2 = X_win_raw[:, acc_cols] * acc_scale
    subplot_specs = [[{"secondary_y": False}], [{"secondary_y": dataset_key == "pamap2"}]]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.16,
        specs=subplot_specs,
        subplot_titles=(spec["acc_label"], spec["sec_label"]),
    )
    axis_colors = ["#1D4ED8", "#0F766E", "#B45309"]
    for idx_axis, (col_idx, ax_lbl) in enumerate(zip(acc_cols, ["X", "Y", "Z"])):
        ch_name = spec["channel_names"][col_idx]
        fig.add_trace(
            go.Scatter(
                x=t_ax,
                y=acc_ms2[:, idx_axis],
                mode="lines",
                name=f"{ch_name} ({ax_lbl})",
                line=dict(width=1.6, color=axis_colors[idx_axis]),
            ),
            row=1,
            col=1,
        )

    sec_cols = spec["sec_cols"]
    if dataset_key == "mhealth":
        sec_colors = ["#B91C1C", "#475569"]
        for c_idx, clr in zip(sec_cols, sec_colors):
            fig.add_trace(
                go.Scatter(
                    x=t_ax,
                    y=X_win_raw[:, c_idx],
                    mode="lines",
                    name=spec["channel_names"][c_idx],
                    line=dict(width=1.5, color=clr),
                ),
                row=2,
                col=1,
            )
    elif dataset_key == "pamap2":
        fig.add_trace(
            go.Scatter(
                x=t_ax,
                y=X_win_raw[:, 0],
                mode="lines",
                name="heart_rate (bpm)",
                line=dict(width=2.1, color="#B91C1C"),
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
        for c_idx, clr in zip(sec_cols[1:], axis_colors):
            fig.add_trace(
                go.Scatter(
                    x=t_ax,
                    y=X_win_raw[:, c_idx],
                    mode="lines",
                    name=spec["channel_names"][c_idx],
                    line=dict(width=1.3, dash="dot", color=clr),
                ),
                row=2,
                col=1,
                secondary_y=True,
            )
    else:
        for c_idx, clr in zip(sec_cols, axis_colors):
            fig.add_trace(
                go.Scatter(
                    x=t_ax,
                    y=X_win_raw[:, c_idx],
                    mode="lines",
                    name=spec["channel_names"][c_idx],
                    line=dict(width=1.5, color=clr),
                ),
                row=2,
                col=1,
            )

    fig.update_layout(
        height=410,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0.0, font=dict(size=10)),
        **PLOTLY_LAYOUT_BASE,
    )
    fig.update_xaxes(title_text="Window Time (s)", row=2, col=1, gridcolor="#E2E8F0")
    fig.update_yaxes(title_text="m/s^2", row=1, col=1, gridcolor="#E2E8F0")
    if dataset_key == "pamap2":
        fig.update_yaxes(title_text="HR (bpm)", row=2, col=1, secondary_y=False, gridcolor="#E2E8F0")
        fig.update_yaxes(title_text="Gyro (rad/s)", row=2, col=1, secondary_y=True, showgrid=False)
    else:
        fig.update_yaxes(
            title_text="mV" if dataset_key == "mhealth" else "rad/s",
            row=2,
            col=1,
            gridcolor="#E2E8F0",
        )
    return fig


def _plot_top5_probs(res: InferenceResult, class_names: Dict[int, str], conf_threshold: float, title: str) -> go.Figure:
    probs = res.probs
    top_idx = np.argsort(probs)[::-1][:5][::-1]
    labels = [class_names.get(int(i), str(i)) for i in top_idx]
    vals = [float(probs[int(i)]) * 100.0 for i in top_idx]
    colors = ["#1D4ED8" if int(i) == res.pred_class else "#94A3B8" for i in top_idx]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.add_vline(
        x=conf_threshold * 100.0,
        line_width=1.4,
        line_dash="dash",
        line_color="#B45309",
    )
    fig.add_annotation(
        x=conf_threshold * 100.0,
        y=1.06,
        yref="paper",
        text=f"Thresh {conf_threshold * 100:.0f}%",
        showarrow=False,
        font=dict(size=11, color="#B45309"),
    )
    layout_cfg = {**PLOTLY_LAYOUT_BASE, "margin": dict(l=48, r=36, t=64, b=42)}
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#0F172A")),
        height=390,
        xaxis=dict(range=[0, 124], title="Posterior Probability (%)", gridcolor="#E2E8F0"),
        yaxis=dict(title="", automargin=True),
        **layout_cfg,
    )
    return fig


def _render_tab1_telemetry(
    dataset_key: str,
    spec: Dict[str, Any],
    X_win_raw: np.ndarray,
    y_true_val: Optional[int],
    engine_choice: str,
    res_dl: Optional[InferenceResult],
    res_cl: Optional[InferenceResult],
    primary_res: InferenceResult,
    biomech: Dict[str, float],
    conf_threshold: float,
    window_idx: int,
    n_windows: int,
) -> None:
    uncertain = primary_res.confidence < conf_threshold
    tier_color = "#B45309" if uncertain else TIER_HEX[primary_res.risk_tier]
    tier_bg = "#FFFBEB" if uncertain else TIER_BG[primary_res.risk_tier]

    pred_title = f"{primary_res.pred_label}" + (" [UNCERTAIN]" if uncertain else "")
    gt_txt = (
        f"Ground Truth: {spec['class_names'].get(int(y_true_val), str(y_true_val))}"
        if y_true_val is not None
        else "Ground Truth: Unlabeled Stream"
    )
    match_txt = ""
    if y_true_val is not None:
        match_txt = " | MATCH" if primary_res.pred_class == int(y_true_val) else " | MISMATCH"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        _render_kpi_card(
            f"Prediction ({window_idx + 1}/{n_windows})",
            pred_title,
            f"{gt_txt}{match_txt}",
            accent_hex="#B45309" if uncertain else "#0F172A",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        _render_kpi_card(
            "Model Confidence",
            f"{primary_res.confidence * 100:.1f}%",
            f"Threshold: {conf_threshold * 100:.0f}% ({primary_res.model_label.split('(')[0].strip()})",
            accent_hex="#B45309" if uncertain else "#1D4ED8",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _render_kpi_card(
            "REBA Ergonomic Tier",
            f"REBA {primary_res.reba_score} // {TIER_SHORT[primary_res.risk_tier]}",
            primary_res.risk_tier_name,
            accent_hex=tier_color,
            bg_hex=tier_bg,
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _render_kpi_card(
            "Biomechanical Load",
            f"{biomech['mean_dyn_load_ms2']:.2f} m/s^2",
            f"Peak: {biomech['peak_dyn_load_ms2']:.2f} m/s^2 | {spec['sec_metric_name']}: {biomech['sec_scalar']:.2f} {spec['sec_metric_unit']}",
        ),
        unsafe_allow_html=True,
    )
    c5.markdown(
        _render_kpi_card(
            "Measured B=1 Latency",
            f"{primary_res.e2e_ms:.3f} ms",
            f"Pred: {primary_res.pred_ms:.3f} ms | {primary_res.model_size_kb:.1f} KB",
            accent_hex="#15803D" if primary_res.e2e_ms < 10.0 else "#B45309",
        ),
        unsafe_allow_html=True,
    )

    action_txt = get_ohs_action(
        primary_res.risk_tier, primary_res.confidence, conf_threshold, biomech["peak_dyn_load_ms2"]
    )
    st.markdown(
        f"<div class='alert-strip' style='border-left: 4px solid {tier_color};'>"
        f"<strong>OHS Decision Directive:</strong> {action_txt}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if engine_choice == "Dual Side-by-Side Comparison" and res_dl is not None and res_cl is not None:
        agree = "AGREE" if res_dl.pred_class == res_cl.pred_class else "DISAGREE"
        st.markdown(
            f"<div class='alert-strip' style='border-left: 4px solid #1D4ED8;'>"
            f"<strong>Dual Comparison ({agree}):</strong> "
            f"{res_dl.model_label} -> <code>{res_dl.pred_label}</code> ({res_dl.confidence*100:.1f}%, {res_dl.e2e_ms:.2f} ms, {res_dl.model_size_kb:.1f} KB) "
            f"&nbsp;|&nbsp; "
            f"{res_cl.model_label} -> <code>{res_cl.pred_label}</code> ({res_cl.confidence*100:.1f}%, {res_cl.e2e_ms:.2f} ms, {res_cl.model_size_kb:.1f} KB)"
            f"</div>",
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        st.plotly_chart(_plot_oscilloscope(X_win_raw, dataset_key, int(spec["hz"])), width="stretch")
    with col_right:
        if engine_choice == "Dual Side-by-Side Comparison" and res_dl is not None and res_cl is not None:
            t_dl, t_cl = st.tabs(["HybridCNNCfC Probabilities", "Classical ML Probabilities"])
            with t_dl:
                st.plotly_chart(
                    _plot_top5_probs(res_dl, spec["class_names"], conf_threshold, f"Top-5: {res_dl.model_label}"),
                    width="stretch",
                )
            with t_cl:
                st.plotly_chart(
                    _plot_top5_probs(res_cl, spec["class_names"], conf_threshold, f"Top-5: {res_cl.model_label}"),
                    width="stretch",
                )
        else:
            st.plotly_chart(
                _plot_top5_probs(
                    primary_res, spec["class_names"], conf_threshold, f"Top-5 Posterior: {primary_res.model_label}"
                ),
                width="stretch",
            )


def _render_tab2_shift_ledger(
    dataset_key: str,
    spec: Dict[str, Any],
    primary_bundle: LoadedModelBundle,
    X_subj: np.ndarray,
    y_subj: Optional[np.ndarray],
    selected_subject: int,
    conf_threshold: float,
) -> None:
    step_sec = float(spec["step_sec"])
    c_btn, c_info = st.columns([1.0, 2.5])
    with c_btn:
        if st.button("Evaluate Full Subject Shift", width="stretch"):
            _populate_full_subject(
                dataset_key, primary_bundle, X_subj, y_subj, selected_subject, step_sec, conf_threshold
            )
    with c_info:
        n_rec = len(st.session_state["shift_history"])
        st.caption(
            f"Recorded windows in active session ledger: {n_rec} / {len(X_subj)} "
            f"(1 window step = {step_sec:.2f} s; post-classification REBA tiers Low 1-3, Moderate 4-7, High 8-10)."
        )

    ledger_df = build_shift_ledger_df(list(st.session_state["shift_history"].values()), step_sec)
    risk_summary_df = compute_risk_time_summary(ledger_df, step_sec)
    incidents_df = extract_incidents_df(ledger_df)

    col_curve, col_bar = st.columns([1.4, 1.0])
    with col_curve:
        fig_cum = go.Figure()
        short_trace = len(ledger_df) < 3
        trace_mode = "lines+markers" if short_trace else "lines"
        if not ledger_df.empty:
            fig_cum.add_trace(
                go.Scatter(
                    x=ledger_df["time_sec"],
                    y=ledger_df["cum_pred_reba_min"],
                    mode=trace_mode,
                    name=f"Predicted Cum. REBA ({primary_bundle.model_name})",
                    line=dict(color="#1D4ED8", width=2.2),
                    marker=dict(size=7) if short_trace else None,
                )
            )
            if ledger_df["cum_true_reba_min"].notna().all():
                fig_cum.add_trace(
                    go.Scatter(
                        x=ledger_df["time_sec"],
                        y=ledger_df["cum_true_reba_min"],
                        mode=trace_mode,
                        name="Ground Truth Cum. REBA",
                        line=dict(color="#0F172A", width=1.8, dash="dash"),
                        marker=dict(size=6) if short_trace else None,
                    )
                )
        x_cfg: Dict[str, Any] = dict(title="Elapsed Shift Time (s)", gridcolor="#E2E8F0")
        if short_trace:
            x_cfg["range"] = [0, 10]
        fig_cum.update_layout(
            title=dict(text="Cumulative Shift REBA Load (REBA-minutes)", font=dict(size=13)),
            height=345,
            xaxis=x_cfg,
            yaxis=dict(title="Cumulative REBA-min", rangemode="tozero", gridcolor="#E2E8F0"),
            legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.0),
            **PLOTLY_LAYOUT_BASE,
        )
        st.plotly_chart(fig_cum, width="stretch")

    with col_bar:
        fig_tier = go.Figure(
            go.Bar(
                x=risk_summary_df["Risk Tier"],
                y=risk_summary_df["Duration (s)"],
                marker=dict(color=[TIER_HEX[t] for t in risk_summary_df["risk_tier"]]),
                text=[f"{s:.1f}s ({p:.1f}%)" for s, p in zip(risk_summary_df["Duration (s)"], risk_summary_df["Share (%)"])],
                textposition="outside",
            )
        )
        fig_tier.update_layout(
            title=dict(text="Risk-Tier Exposure Time Distribution", font=dict(size=13)),
            height=330,
            xaxis=dict(title=""),
            yaxis=dict(title="Exposure Duration (s)", gridcolor="#E2E8F0"),
            **PLOTLY_LAYOUT_BASE,
        )
        st.plotly_chart(fig_tier, width="stretch")

    st.markdown("#### Engineering Incident Log (REBA >= 8, Peak Dynamic Load > 5.0 m/s^2, or Uncertain)")
    if incidents_df.empty:
        st.info("No high-risk, dynamic exceedance, or low-confidence incidents recorded in current ledger.")
    else:
        st.dataframe(incidents_df.tail(50), width="stretch", hide_index=True, height=230)

    dl1, dl2, _ = st.columns([1.0, 1.0, 2.0])
    meta = {
        "dataset": spec["display_name"],
        "subject_id": int(selected_subject),
        "model": primary_bundle.variant_label,
        "confidence_threshold": float(conf_threshold),
        "recorded_windows": int(len(ledger_df)),
    }
    dl1.download_button(
        "Download Shift Audit (CSV)",
        data=export_audit_csv(ledger_df),
        file_name=f"aeroergo_shift_audit_{dataset_key}_S{selected_subject}.csv",
        mime="text/csv",
        width="stretch",
    )
    dl2.download_button(
        "Download Shift Audit (JSON)",
        data=export_audit_json(ledger_df, meta, risk_summary_df, incidents_df),
        file_name=f"aeroergo_shift_audit_{dataset_key}_S{selected_subject}.json",
        mime="application/json",
        width="stretch",
    )


def _render_tab3_perturbation_lab(
    dataset_key: str,
    spec: Dict[str, Any],
    X_win_raw: np.ndarray,
    models: Dict[str, LoadedModelBundle],
    conf_threshold: float,
) -> None:
    has_mag = len(spec["mag_cols"]) > 0
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sigma = st.slider("Gaussian Sensor Noise (sigma)", 0.0, 2.0, 0.25, 0.05, key="pert_sigma")
    with c2:
        dropout_pct = st.slider("Random Packet Dropout (%)", 0, 50, 10, 5, key="pert_dropout")
    with c3:
        mag_bias = st.slider(
            "Magnetometer DC Bias (uT / raw)",
            0.0,
            60.0,
            15.0 if has_mag else 0.0,
            2.5,
            disabled=not has_mag,
            key="pert_mag",
        )
    with c4:
        pert_seed = st.number_input("Noise RNG Seed", min_value=0, max_value=9999, value=42, step=1, key="pert_seed")

    dl_bundle = models["dl"]
    cl_bundle = models["classical"]

    # Use training-derived channel scales so sigma is physically comparable across axes
    ref_scales = cl_bundle.signal_scaler.scale_ if len(cl_bundle.signal_scaler.scale_) == X_win_raw.shape[1] else None
    X_pert = apply_perturbations(
        X_win_raw,
        dataset_key=dataset_key,
        gaussian_sigma=float(sigma),
        dropout_rate=float(dropout_pct) / 100.0,
        mag_dc_bias=float(mag_bias) if has_mag else 0.0,
        channel_scales=ref_scales,
        seed=int(pert_seed),
    )

    clean_dl = infer_single_window(dl_bundle, X_win_raw, dataset_key)
    pert_dl = infer_single_window(dl_bundle, X_pert, dataset_key)
    clean_cl = infer_single_window(cl_bundle, X_win_raw, dataset_key)
    pert_cl = infer_single_window(cl_bundle, X_pert, dataset_key)

    col_a, col_b = st.columns(2)
    with col_a:
        flip_dl = "STABLE" if clean_dl.pred_class == pert_dl.pred_class else "FLIPPED"
        delta_dl = (pert_dl.confidence - clean_dl.confidence) * 100.0
        st.markdown(
            _render_kpi_card(
                f"Edge DL: {dl_bundle.variant_label}",
                f"{clean_dl.pred_label} -> {pert_dl.pred_label}",
                f"[{flip_dl}] Conf: {clean_dl.confidence*100:.1f}% -> {pert_dl.confidence*100:.1f}% ({delta_dl:+.1f} pp) | "
                f"REBA {clean_dl.reba_score} -> {pert_dl.reba_score}",
                accent_hex="#15803D" if flip_dl == "STABLE" else "#B91C1C",
            ),
            unsafe_allow_html=True,
        )
    with col_b:
        flip_cl = "STABLE" if clean_cl.pred_class == pert_cl.pred_class else "FLIPPED"
        delta_cl = (pert_cl.confidence - clean_cl.confidence) * 100.0
        st.markdown(
            _render_kpi_card(
                f"Classical ML: {cl_bundle.variant_label}",
                f"{clean_cl.pred_label} -> {pert_cl.pred_label}",
                f"[{flip_cl}] Conf: {clean_cl.confidence*100:.1f}% -> {pert_cl.confidence*100:.1f}% ({delta_cl:+.1f} pp) | "
                f"REBA {clean_cl.reba_score} -> {pert_cl.reba_score}",
                accent_hex="#15803D" if flip_cl == "STABLE" else "#B91C1C",
            ),
            unsafe_allow_html=True,
        )

    # Waveform Clean vs Perturbed Overlay (Primary Acc Z-axis + Magnetometer X if present)
    t_ax = np.arange(X_win_raw.shape[0], dtype=np.float64) / float(spec["hz"])
    acc_col = spec["acc_cols"][2]
    acc_scale = float(spec["acc_to_ms2"])

    fig_cmp = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Waveform Corruption ({spec['channel_names'][acc_col]})",
            "Posterior Confidence Comparison (Clean vs Perturbed)",
        ),
    )
    fig_cmp.add_trace(
        go.Scatter(x=t_ax, y=X_win_raw[:, acc_col] * acc_scale, mode="lines", name="Clean Signal", line=dict(color="#0F172A", width=1.6)),
        row=1,
        col=1,
    )
    fig_cmp.add_trace(
        go.Scatter(x=t_ax, y=X_pert[:, acc_col] * acc_scale, mode="lines", name="Perturbed Signal", line=dict(color="#B91C1C", width=1.3, dash="dot")),
        row=1,
        col=1,
    )

    categories = [
        f"{dl_bundle.model_name}<br>Clean",
        f"{dl_bundle.model_name}<br>Perturbed",
        f"{cl_bundle.model_name}<br>Clean",
        f"{cl_bundle.model_name}<br>Perturbed",
    ]
    confs = [
        clean_dl.confidence * 100.0,
        pert_dl.confidence * 100.0,
        clean_cl.confidence * 100.0,
        pert_cl.confidence * 100.0,
    ]
    bar_colors = [
        "#1D4ED8",
        "#15803D" if pert_dl.pred_class == clean_dl.pred_class and pert_dl.confidence >= conf_threshold else "#B91C1C",
        "#0F766E",
        "#15803D" if pert_cl.pred_class == clean_cl.pred_class and pert_cl.confidence >= conf_threshold else "#B91C1C",
    ]
    fig_cmp.add_trace(
        go.Bar(
            x=categories,
            y=confs,
            marker=dict(color=bar_colors),
            text=[f"{v:.1f}%" for v in confs],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig_cmp.update_layout(height=360, **PLOTLY_LAYOUT_BASE)
    fig_cmp.update_xaxes(title_text="Time (s)", row=1, col=1, gridcolor="#E2E8F0")
    fig_cmp.update_yaxes(title_text="m/s^2", row=1, col=1, gridcolor="#E2E8F0")
    fig_cmp.update_yaxes(range=[0, 112], title_text="Confidence (%)", row=1, col=2, gridcolor="#E2E8F0")
    st.plotly_chart(fig_cmp, width="stretch")


def _render_tab4_xai_audit(dataset_key: str, artifacts: Dict[str, pd.DataFrame]) -> None:
    st.caption(
        "Live interactive views backed directly by frozen Phase 3-5 CSV audit tables in results/ "
        "(SHAP cross-method attribution, magnetometer pruning ablation, accuracy-latency Pareto, and 5-Fold/3-Seed stats)."
    )

    shap_grp = artifacts["shap_groups"]
    shap_ch = artifacts["shap_channels"]
    bench = artifacts["benchmark"]
    prun = artifacts["xai_pruning"]
    rob = artifacts["robustness_stats"]

    col1, col2 = st.columns(2)
    with col1:
        sub_grp = shap_grp[(shap_grp["dataset_key"] == dataset_key) & (shap_grp["group_type"] == "anatomical_region")]
        if not sub_grp.empty:
            fig_g = go.Figure()
            for mf, clr in [("Classical_ML", "#0F766E"), ("Deep_Learning", "#1D4ED8"), ("Deep_Learning_HR", "#B45309")]:
                part = sub_grp[sub_grp["model_family"] == mf]
                if part.empty:
                    continue
                lbl = f"{part.iloc[0]['model_name']} ({part.iloc[0]['channel_tag']})"
                fig_g.add_trace(
                    go.Bar(name=lbl, x=part["group_name"], y=part["importance_pct"], marker=dict(color=clr))
                )
            fig_g.update_layout(
                title=dict(text=f"SHAP Anatomical Attribution Share ({dataset_key.upper()})", font=dict(size=13)),
                barmode="group",
                height=355,
                yaxis=dict(title="Attribution Share (%)", gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.0, font=dict(size=10)),
                **PLOTLY_LAYOUT_BASE,
            )
            st.plotly_chart(fig_g, width="stretch")

    with col2:
        sub_ch = (
            shap_ch[(shap_ch["dataset_key"] == dataset_key) & (shap_ch["model_family"] == "Deep_Learning")]
            .sort_values("importance_pct", ascending=False)
            .head(10)
        )
        if not sub_ch.empty:
            sub_ch = sub_ch.iloc[::-1]
            fig_c = go.Figure(
                go.Bar(
                    x=sub_ch["importance_pct"],
                    y=sub_ch["channel_name"],
                    orientation="h",
                    marker=dict(color="#1D4ED8"),
                    text=[f"{v:.1f}%" for v in sub_ch["importance_pct"]],
                    textposition="outside",
                )
            )
            fig_c.update_layout(
                title=dict(text=f"Top-10 HybridCNNCfC SHAP Channels ({dataset_key.upper()})", font=dict(size=13)),
                height=355,
                xaxis=dict(title="SHAP Importance (%)", range=[0, max(sub_ch["importance_pct"]) * 1.25], gridcolor="#E2E8F0"),
                yaxis=dict(automargin=True),
                **PLOTLY_LAYOUT_BASE,
            )
            st.plotly_chart(fig_c, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        ds_csv = DATASET_SPECS[dataset_key]["csv_name"]
        b_sub = bench[(bench["dataset"] == ds_csv) & (bench["weight_strategy"] == "effective_number") & (~bench["include_hr"])]
        if b_sub.empty:
            b_sub = bench[(bench["dataset"] == ds_csv) & (bench["weight_strategy"] == "effective_number")]
        if not b_sub.empty:
            b_sub = (
                b_sub.sort_values(["val_macro_f1", "macro_f1"], ascending=False)
                .drop_duplicates(subset=["model", "representation"], keep="first")
                .sort_values("latency_e2e_p50_ms")
                .reset_index(drop=True)
            )
            pos_by_model = {
                "BiLSTM": "top center",
                "HybridCNNCfC": "bottom left",
                "CausalLSTM": "top left",
                "ExtraTrees": "top center",
                "RandomForest": "bottom center",
                "HistGradientBoosting": "bottom left",
                "LogisticRegression": "top right",
                "LinearSVC": "bottom right",
            }
            pos_cycle = ["top center", "bottom center", "middle right", "top left", "bottom right", "top right"]
            b_sub["_textpos"] = [
                pos_by_model.get(str(m), pos_cycle[i % len(pos_cycle)])
                for i, m in enumerate(b_sub["model"].tolist())
            ]
            fig_p = go.Figure()
            for rep, sym, clr in [
                ("raw_timeseries", "circle", "#1D4ED8"),
                ("extracted_features", "triangle-up", "#B45309"),
                ("official_561_tabular", "square", "#15803D"),
            ]:
                rp = b_sub[b_sub["representation"] == rep]
                if rp.empty:
                    continue
                short_lbl = rp["model"].astype(str)
                if ds_csv == "UCI_HAR":
                    rep_tag = "561" if rep == "official_561_tabular" else ("ext" if rep == "extracted_features" else "raw")
                    short_lbl = rp["model"].astype(str) + f" ({rep_tag})"
                fig_p.add_trace(
                    go.Scatter(
                        x=rp["latency_e2e_p50_ms"],
                        y=rp["macro_f1"],
                        mode="markers+text",
                        name=rep,
                        text=short_lbl,
                        textposition=rp["_textpos"].tolist(),
                        textfont=dict(size=9),
                        hovertemplate="%{text}<br>Macro-F1: %{y:.4f}<br>E2E p50: %{x:.3f} ms<extra></extra>",
                        marker=dict(
                            symbol=sym,
                            color=clr,
                            size=np.clip(np.sqrt(rp["model_size_kb"]) * 0.45, 9, 26),
                            line=dict(width=1, color="#0F172A"),
                        ),
                    )
                )
            min_x = float(b_sub["latency_e2e_p50_ms"].min())
            max_x = float(b_sub["latency_e2e_p50_ms"].max())
            fig_p.update_layout(
                title=dict(text=f"Pareto: Test Macro-F1 vs Single-Window Latency ({ds_csv})", font=dict(size=13)),
                height=365,
                xaxis=dict(
                    type="log",
                    range=[float(np.log10(min_x * 0.75)), float(np.log10(max_x * 1.45))],
                    title="E2E p50 Latency (ms, log)",
                    gridcolor="#E2E8F0",
                ),
                yaxis=dict(range=[0.72, 1.06], title="Held-Out Test Macro-F1", gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="top", y=-0.20, x=0.0, font=dict(size=10)),
                **PLOTLY_LAYOUT_BASE,
            )
            st.plotly_chart(fig_p, width="stretch")

    with col4:
        st.markdown("<div class='kpi-label' style='margin: 2px 0 6px 0;'>XAI Magnetometer Pruning Ablation</div>", unsafe_allow_html=True)
        st.dataframe(
            prun[["dataset", "model", "channel_config", "macro_f1", "delta_macro_f1_vs_full", "min_class_recall", "latency_e2e_p50_ms"]],
            width="stretch",
            hide_index=True,
            height=165,
        )
        st.markdown("<div class='kpi-label' style='margin: 12px 0 6px 0;'>Statistical Validation Summary (5-Fold CV &amp; 3-Seed)</div>", unsafe_allow_html=True)
        st.dataframe(
            rob[rob["section"] == "Summary_Mean_Std"][["dataset", "comparison", "n_runs", "notes"]],
            width="stretch",
            hide_index=True,
            height=155,
        )


def _render_workspace(
    dataset_key: str,
    spec: Dict[str, Any],
    replay: ReplayDataset,
    models: Dict[str, LoadedModelBundle],
    artifacts: Dict[str, pd.DataFrame],
    selected_subject: int,
    engine_choice: str,
    conf_threshold: float,
    cadence_sec: float,
    tick_stream: bool,
) -> None:
    subj_mask = replay.subjects == int(selected_subject)
    X_subj = replay.X_raw[subj_mask]
    y_subj = replay.y_true[subj_mask] if replay.y_true is not None else None
    n_windows = len(X_subj)
    if n_windows == 0:
        st.error(f"No windows found for subject {selected_subject}.")
        return

    max_idx = n_windows - 1
    if tick_stream and st.session_state["is_playing"] and not st.session_state["manual_nav"]:
        if st.session_state["stream_idx"] < max_idx:
            st.session_state["stream_idx"] += 1
        else:
            st.session_state["is_playing"] = False
    st.session_state["manual_nav"] = False

    w_idx = int(np.clip(st.session_state["stream_idx"], 0, max_idx))
    st.session_state["stream_idx"] = w_idx
    X_win = X_subj[w_idx]
    y_true_val = int(y_subj[w_idx]) if y_subj is not None else None

    res_dl: Optional[InferenceResult] = None
    res_cl: Optional[InferenceResult] = None
    if engine_choice == "HybridCNNCfC (PyTorch Edge)":
        res_dl = infer_single_window(models["dl"], X_win, dataset_key)
        primary_bundle = models["dl"]
        primary_res = res_dl
    elif engine_choice == "Best Classical ML":
        res_cl = infer_single_window(models["classical"], X_win, dataset_key)
        primary_bundle = models["classical"]
        primary_res = res_cl
    else:
        res_dl = infer_single_window(models["dl"], X_win, dataset_key)
        res_cl = infer_single_window(models["classical"], X_win, dataset_key)
        primary_bundle = models["dl"]
        primary_res = res_dl

    biomech = compute_window_biomechanics(X_win, dataset_key)
    _record_step(
        dataset_key,
        w_idx,
        float(spec["step_sec"]),
        selected_subject,
        primary_res,
        y_true_val,
        biomech,
        conf_threshold,
    )

    # Top Avionic Header Bar
    status_txt = f"LIVE STREAM ({cadence_sec:.1f}s)" if st.session_state["is_playing"] else "PAUSED // STANDBY"
    status_color = "#15803D" if st.session_state["is_playing"] else "#475569"
    status_bg = "#F0FDF4" if st.session_state["is_playing"] else "#F1F5F9"
    st.markdown(
        f"<div class='aero-header'>"
        f"<div class='aero-title'>AEROERGO // OHS BIOMECHANICAL TELEMETRY &amp; DECISION SUPPORT</div>"
        f"<div class='aero-meta'>"
        f"<span class='aero-badge' style='color:{status_color};background:{status_bg};border-color:{status_color};'>{status_txt}</span>"
        f" &nbsp;|&nbsp; {spec['display_name']} ({spec['hz']} Hz, win={spec['window_size']})"
        f" &nbsp;|&nbsp; Subject S{selected_subject}"
        f" &nbsp;|&nbsp; {primary_res.model_label}"
        f" &nbsp;|&nbsp; Window {w_idx + 1}/{n_windows}"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Telemetry & Inference Console",
            "Ergonomic Exposure & Shift REBA Ledger",
            "Live Robustness & Perturbation Lab",
            "XAI Sensor Attribution & Validated Audit",
        ]
    )

    with tab1:
        _render_tab1_telemetry(
            dataset_key,
            spec,
            X_win,
            y_true_val,
            engine_choice,
            res_dl,
            res_cl,
            primary_res,
            biomech,
            conf_threshold,
            w_idx,
            n_windows,
        )
    with tab2:
        _render_tab2_shift_ledger(
            dataset_key,
            spec,
            primary_bundle,
            X_subj,
            y_subj,
            selected_subject,
            conf_threshold,
        )
    with tab3:
        _render_tab3_perturbation_lab(dataset_key, spec, X_win, models, conf_threshold)
    with tab4:
        _render_tab4_xai_audit(dataset_key, artifacts)


# Pre-decorated non-blocking Streamlit 1.64 fragments (zero blocking waits!)
def _render_body_static(*args: Any, **kwargs: Any) -> None:
    _render_workspace(*args, tick_stream=False, **kwargs)


@st.fragment(run_every=0.5)
def _render_body_05(*args: Any, **kwargs: Any) -> None:
    _render_workspace(*args, tick_stream=True, **kwargs)


@st.fragment(run_every=1.0)
def _render_body_10(*args: Any, **kwargs: Any) -> None:
    _render_workspace(*args, tick_stream=True, **kwargs)


@st.fragment(run_every=2.0)
def _render_body_20(*args: Any, **kwargs: Any) -> None:
    _render_workspace(*args, tick_stream=True, **kwargs)


def main() -> None:
    _init_state()

    with st.sidebar:
        st.markdown("### Telemetry Control Panel")
        data_source = st.radio(
            "Input Stream Source",
            ["Held-Out Test Replay", "Custom Sensor Stream (.csv / .log)"],
            index=0,
        )

        dataset_options = {
            "uci_har": "UCI HAR (50 Hz, 9ch Smartphone)",
            "mhealth": "mHealth (50 Hz, 23ch Multi-Body + ECG)",
            "pamap2": "PAMAP2 Protocol (100 Hz, 28ch IMU + HR)",
        }
        dataset_key = st.selectbox(
            "Dataset Protocol",
            list(dataset_options.keys()),
            format_func=lambda k: dataset_options[k],
            index=1,
        )
        spec = DATASET_SPECS[dataset_key]

        pamap2_variant = "28ch_hr"
        if dataset_key == "pamap2":
            pamap2_variant = st.radio(
                "PAMAP2 Edge DL Model",
                ["28ch_hr", "27ch_imu"],
                format_func=lambda v: "HybridCNNCfC 28ch (+HR)" if v == "28ch_hr" else "HybridCNNCfC 27ch (IMU only, Val best)",
                index=0,
            )

        engine_choice = st.radio(
            "Inference Engine",
            [
                "HybridCNNCfC (PyTorch Edge)",
                "Best Classical ML",
                "Dual Side-by-Side Comparison",
            ],
            index=0,
        )

        uploaded_replay: Optional[ReplayDataset] = None
        if data_source == "Custom Sensor Stream (.csv / .log)":
            up = st.file_uploader(
                f"Upload {spec['display_name']} Stream",
                type=["csv", "log", "dat", "txt"],
            )
            if up is not None:
                try:
                    uploaded_replay = parse_uploaded_stream(up.getvalue(), up.name, dataset_key)
                except ValueError as exc:
                    st.error(f"Stream parse error: {exc}")
                    return
            else:
                st.info("Upload a CSV/LOG sensor stream or switch to Held-Out Test Replay.")
                return
            replay = uploaded_replay
        else:
            replay = _cached_replay(dataset_key)

        selected_subject = st.selectbox(
            "Held-Out Subject",
            replay.subject_ids,
            format_func=lambda sid: f"Subject S{sid}" if sid != 999 else "Uploaded Subject Stream",
        )

        # Reset shift ledger if dataset / subject / variant / engine changed
        ctx_key = f"{data_source}|{dataset_key}|{selected_subject}|{pamap2_variant}|{engine_choice}"
        if st.session_state["stream_context"] != ctx_key:
            st.session_state["stream_context"] = ctx_key
            st.session_state["stream_idx"] = 0
            st.session_state["is_playing"] = False
            st.session_state["shift_history"] = {}
            st.session_state["manual_nav"] = True

        n_subj_windows = int((replay.subjects == int(selected_subject)).sum())
        max_idx = max(n_subj_windows - 1, 0)
        st.session_state["stream_idx"] = int(np.clip(st.session_state["stream_idx"], 0, max_idx))
        st.session_state["window_slider"] = st.session_state["stream_idx"]

        st.markdown("---")
        st.markdown("### Stream Transport")
        b1, b2, b3 = st.columns(3)
        with b1:
            play_lbl = "Pause" if st.session_state["is_playing"] else "Play"
            st.button(play_lbl, on_click=_toggle_play, width="stretch")
        with b2:
            st.button("Step +1", on_click=_step_forward, args=(max_idx,), width="stretch")
        with b3:
            st.button("Reset", on_click=_reset_stream, width="stretch")

        st.slider(
            "Window Index",
            min_value=0,
            max_value=max_idx,
            key="window_slider",
            on_change=_on_slider_change,
        )
        cadence_sec = st.select_slider(
            "Stream Cadence (s)",
            options=[0.5, 1.0, 2.0],
            value=1.0,
        )
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.40,
            max_value=0.95,
            value=0.70,
            step=0.05,
        )

    models = _cached_models(dataset_key, pamap2_variant)
    artifacts = _cached_artifacts()

    render_kwargs = dict(
        dataset_key=dataset_key,
        spec=spec,
        replay=replay,
        models=models,
        artifacts=artifacts,
        selected_subject=int(selected_subject),
        engine_choice=engine_choice,
        conf_threshold=float(conf_threshold),
        cadence_sec=float(cadence_sec),
    )

    if not st.session_state["is_playing"]:
        _render_body_static(**render_kwargs)
    elif cadence_sec <= 0.5:
        _render_body_05(**render_kwargs)
    elif cadence_sec <= 1.0:
        _render_body_10(**render_kwargs)
    else:
        _render_body_20(**render_kwargs)


if __name__ == "__main__":
    main()
