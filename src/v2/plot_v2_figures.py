"""Stage 6 Publication-Grade Figures (600 DPI PNG + Vector PDF) with strict editorial styling & zero-underscore audit."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"
FIGURES_V2_DIR = RESULTS_V2_DIR / "figures"

# Editorial non-blue Q1 palette
PALETTE = {
    "PhysGuard-CfC": "#2D6A4F",       # Forest Green (proposed)
    "ModernTCN-lite": "#1F2937",      # Deep Charcoal
    "HART-lite": "#B07D1E",           # Dark Mustard
    "TinyHAR": "#6B7280",             # Neutral Gray
    "Attend-and-Discriminate": "#7A283B",  # Deep Burgundy
    "Random Forest": "#B54A35",       # Terracotta
    "ExtraTrees": "#8C3B2B",          # Dark Sienna
    "BiLSTM": "#4B5563",              # Slate Gray
    "HybridCNNCfC": "#9CA3AF",        # Silver Gray
    "Hybrid CNN-CfC": "#9CA3AF",      # Silver Gray
}

CLEAN_MODEL_NAMES: Dict[str, str] = {
    "PhysGuard-CfC": "PhysGuard-CfC",
    "ModernTCNLite": "ModernTCN-lite",
    "HARTLite": "HART-lite",
    "TinyHAR": "TinyHAR",
    "AttendAndDiscriminate": "Attend-and-Discriminate",
    "ResNet1DSE": "ResNet1D-SE",
    "DeepConvLSTM": "DeepConvLSTM",
    "BiLSTM": "BiLSTM",
    "HybridCNNCfC": "Hybrid CNN-CfC",
    "ExtraTrees": "ExtraTrees",
    "RandomForest": "Random Forest",
    "LinearSVC": "Linear SVC",
}


def _configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#D1D5DB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#000000",
        "legend.framealpha": 0.95,
    })


def _clean_label(s: str) -> str:
    s = CLEAN_MODEL_NAMES.get(s, s)
    return s.replace("_", " ").strip()


def _assert_clean_journal_text(fig: plt.Figure, fname: str) -> None:
    """Enforce zero underscores and zero internal Phase tags in any visible non-math figure text."""
    import re
    bad = []
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text()
        if not s or not s.strip():
            continue
        plain = re.sub(r"\$[^$]*\$", "", s)
        if "_" in plain or "Phase " in s or "phase " in s:
            bad.append(s)
    assert not bad, f"Forbidden underscore or internal Phase label in {fname}: {bad}"


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_V2_DIR.mkdir(parents=True, exist_ok=True)
    _assert_clean_journal_text(fig, stem)
    for ax in fig.axes:
        for sp in ax.spines.values():
            sp.set_color("#000000")
            sp.set_linewidth(0.8)
    png_path = FIGURES_V2_DIR / f"{stem}.png"
    pdf_path = FIGURES_V2_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  [FIG] Saved {png_path.name} (600 DPI) + {pdf_path.name}")


def plot_fig1_architecture() -> None:
    """Figure 1: Left-to-right tensor-flow architectural diagram of PhysGuard-CfC."""
    eq_path = RESULTS_V2_DIR / "v2_edge_quantization.csv"
    footer_txt = "Edge Budget: PhysGuard-CfC | ARM Cortex-M4/M7 Deployable"
    if eq_path.is_file():
        eq_df = pd.read_csv(eq_path)
        pg_df = eq_df[eq_df["model"] == "PhysGuard-CfC"]
        if len(pg_df):
            p_lo, p_hi = pg_df["params"].min() / 1000.0, pg_df["params"].max() / 1000.0
            f_lo, f_hi = pg_df["fp32_size_kb"].min(), pg_df["fp32_size_kb"].max()
            i_lo, i_hi = pg_df["mcu_flash_int8_kb"].min(), pg_df["mcu_flash_int8_kb"].max()
            footer_txt = (
                f"Verified 7-Corpus Budget: {p_lo:.1f}K–{p_hi:.1f}K Parameters  |  "
                f"{f_lo:.0f}–{f_hi:.0f} KB FP32  |  {i_lo:.1f}–{i_hi:.1f} KB MCU INT8  |  Fits ARM Cortex-M4 (256 KB SRAM)"
            )

    fig, ax = plt.subplots(figsize=(14.5, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    ax.text(
        50, 39.2,
        "PhysGuard-CfC: Tensor-Flow Architecture & Conformal Safety Gate",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#000000",
    )

    # Top-level main tensor pipeline (6 blocks left-to-right)
    stages = [
        (1.2, 17, 12.2, 17.5, "#F3F4F6", "#1F2937", "Raw Input",
         "Tensor:\n$(B, T, C)$\n\nMulti-IMU,\nAcc, Gyro,\nMag, ECG/HR"),
        (15.6, 17, 16.5, 17.5, "#F8FAFC", "#1F2937", "1. Physics Front-End",
         "Tensor: $(B, T, C_{\\mathrm{eff}})$\n• ZOH Imputation\n• AC-Mag: $x - \\bar{x}$\n  ($\\Delta B$ Bias-Invariant)\n• Norms $\\|\\mathbf{a}\\|_2, \\|\\omega\\|_2$\n• 6D Cues $\\mathbf{q} \\in \\mathbb{R}^6$"),
        (34.3, 17, 16.5, 17.5, "#ECFDF5", "#2D6A4F", "2. Decoupled Stem",
         "Tensor: $(B, C_{\\mathrm{eff}}, F, T')$\n• Isolated $(k,1)$ Conv2D\n  Kernels $(3{\\times}1)$ & $(7{\\times}1)$\n• Zero Cross-Axis Leak\n• Residual Multi-Scale\n• Channel Embed $\\mathbf{e}_c$"),
        (53.0, 17, 16.5, 17.5, "#FFFBEB", "#B07D1E", "3. Gate & Cross-Attn",
         "Tensor: $(B, T', d)$\n• Gate $\\alpha_c \\in (0, 1)$\n• Relative Weight $w_c$\n• Log-Bias Attention\n• Spatial + Attn Pool"),
        (71.7, 17, 13.0, 17.5, "#FEF2F2", "#7A283B", "4. Sparse CfC",
         "Tensor: $(B, K)$\n• AutoNCP Wiring\n• Liquid CfC ODE\n• Temporal Attention\n• KL Consistency"),
        (86.9, 17, 11.9, 17.5, "#F3F4F6", "#2D6A4F", "5. Safety Gate",
         "Decision Set:\n• Val Temp. $T_{\\mathrm{val}}$\n• APS / RAPS\n• CRC Trigger:\n  $p_{\\mathrm{high}} \\geq \\tau_{\\mathrm{CRC}}$\n• $\\mathrm{FNR} \\leq \\alpha$ bound"),
    ]
    for x, y, w, h, fc, ec, title, body in stages:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.25,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=ec)
        ax.text(x + 0.55, y + h - 4.3, body, ha="left", va="top", fontsize=7.0, color="#111827", linespacing=1.30)

    # Arrows connecting main stages
    arrow_xs = [(13.75, 15.25), (32.45, 33.95), (51.15, 52.65), (69.85, 71.35), (85.05, 86.55)]
    for x0, x1 in arrow_xs:
        ax.annotate("", xy=(x1, 25.75), xytext=(x0, 25.75), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1F2937"))

    # Auxiliary OOD & Quality Telemetry Branch underneath stages 1 -> 3 -> 5 (wide box, non-crossing arrows)
    ood_box = patches.FancyBboxPatch(
        (26.5, 6.2), 54.0, 5.8, boxstyle="round,pad=0.3,rounding_size=0.8",
        facecolor="#FFF7ED", edgecolor="#B54A35", linewidth=1.1, linestyle="--", zorder=3,
    )
    ax.add_patch(ood_box)
    ax.text(
        53.5, 9.1,
        "OOD Sensor Fault Monitor: $(1 - \\alpha_c)$ Gate Suppression + Drift $\\|\\mathbf{q} - \\mathbf{q}_{\\mathrm{val}}\\|_2$  (Dead-IMU & Noise Alert)",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#7A283B", zorder=4,
    )
    ax.annotate("", xy=(26.15, 9.1), xytext=(23.8, 16.6), arrowprops=dict(arrowstyle="->", lw=1.1, color="#B54A35", connectionstyle="angle,angleA=-90,angleB=180,rad=3"))
    ax.annotate("", xy=(61.2, 12.35), xytext=(61.2, 16.6), arrowprops=dict(arrowstyle="->", lw=1.1, color="#B54A35"))
    ax.annotate("", xy=(92.8, 16.6), xytext=(80.85, 9.1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#B54A35", connectionstyle="angle,angleA=0,angleB=90,rad=3"))

    ax.text(50, 2.3, footer_txt, ha="center", va="center", fontsize=8.4, style="italic", color="#1F2937")
    _save_fig(fig, "fig1_physguard_architecture")


def plot_fig2_ablation_and_cv() -> None:
    """Figure 2: Component ablation (Clean vs Stressed) + Multi-fold GroupKFold CV."""
    abl = pd.read_csv(RESULTS_V2_DIR / "v2_ablation.csv")
    cv = pd.read_csv(RESULTS_V2_DIR / "v2_groupkfold_cv.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Mean ablation across datasets
    ax0 = axes[0]
    short_var = {
        "(a) HybridCNNCfC (V1)": "(a) Baseline CfC",
        "(b) + Channel-Decoupled Multi-Scale": "(b) +Decoupled",
        "(c) + Reliability Gate & AC-Mag": "(c) +Gate & AC-Mag",
        "(d) + Perturbation Consistency (Full PhysGuard-CfC)": "(d) Full PhysGuard",
    }
    abl["vshort"] = abl["variant"].map(short_var)
    order_v = list(short_var.values())
    g = abl.groupby("vshort", as_index=False).agg({
        "clean_macro_f1": "mean",
        "gauss_sigma1_f1": "mean",
        "imu_drop1_f1": "mean",
    })
    g["vshort"] = pd.Categorical(g["vshort"], categories=order_v, ordered=True)
    g = g.sort_values("vshort")

    x = np.arange(len(g))
    w = 0.25
    b1 = ax0.bar(x - w, g["clean_macro_f1"], width=w, color="#1F2937", edgecolor="#000000", lw=0.6, label="Clean Test")
    b2 = ax0.bar(x, g["imu_drop1_f1"], width=w, color="#2D6A4F", edgecolor="#000000", lw=0.6, label="1-IMU Dropout")
    b3 = ax0.bar(x + w, g["gauss_sigma1_f1"], width=w, color="#B54A35", edgecolor="#000000", lw=0.6, label="Gaussian Noise (sigma=1.0)")
    for cont in (b1, b2, b3):
        ax0.bar_label(cont, fmt="%.3f", fontsize=6.8, padding=2, rotation=90)
    ax0.set_xticks(x)
    ax0.set_xticklabels(order_v, fontsize=8.0)
    ax0.set_ylim(0.0, 1.05)
    ax0.set_ylabel("Mean Macro-F1 Across Multi-Body & Industrial Corpora", fontsize=8.8)
    ax0.set_title("(A) Component Ablation Under Clean & Field Stress Regimes", fontsize=9.8, fontweight="bold")
    ax0.legend(fontsize=7.6, loc="upper left")

    # Right: Multi-fold CV boxplot/point summary
    ax1 = axes[1]
    ds_list = [d for d in ["mHealth", "PAMAP2", "LARa", "Skoda", "Opportunity"] if d in cv["dataset"].unique()]
    models_show = ["PhysGuard-CfC", "ModernTCNLite", "HARTLite", "TinyHAR", "RandomForest"]
    x2 = np.arange(len(ds_list))
    offsets = np.linspace(-0.30, 0.30, len(models_show))
    for i, m in enumerate(models_show):
        lbl = _clean_label(m)
        clr = PALETTE.get(lbl, "#4B5563")
        means, stds = [], []
        for ds in ds_list:
            sub = cv[(cv["dataset"] == ds) & (cv["model"] == m)]["macro_f1"]
            means.append(float(sub.mean()) if len(sub) else 0.0)
            stds.append(float(sub.std(ddof=1)) if len(sub) > 1 else 0.0)
        ax1.errorbar(
            x2 + offsets[i], means, yerr=stds, fmt="o", markersize=5.5, capsize=3,
            color=clr, ecolor=clr, markeredgecolor="#000000", markeredgewidth=0.6, lw=1.2, label=lbl,
        )
    ax1.set_xticks(x2)
    ax1.set_xticklabels(ds_list, fontsize=8.5)
    ax1.set_ylim(0.22, 1.04)
    ax1.set_ylabel("Subject/Episode-Disjoint CV Macro-F1 (Mean +/- Std)", fontsize=8.8)
    ax1.set_title("(B) Multi-Fold Subject & Episode GroupKFold Generalization", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.4, loc="lower left", ncol=2)

    fig.tight_layout()
    _save_fig(fig, "fig2_v2_ablation_and_cv")


def plot_fig3_stress_resilience() -> None:
    """Figure 3: Heavy Field Stress Curves (Gaussian noise, Mag bias, BLE Dropout, 1-IMU Drop)."""
    st = pd.read_csv(RESULTS_V2_DIR / "v2_stress_test.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    models_show = ["PhysGuard-CfC", "ModernTCNLite", "HARTLite", "TinyHAR", "RandomForest"]

    # Panel A: Gaussian noise averaged across all 7 corpora
    ax0 = axes[0]
    g_df = st[st["scenario"] == "gaussian_noise"].groupby(["model", "level"], as_index=False)["macro_f1"].mean()
    for m in models_show:
        sub = g_df[g_df["model"] == m].sort_values("level")
        lbl = _clean_label(m)
        ax0.plot(sub["level"], sub["macro_f1"], marker="o", lw=2.0 if m == "PhysGuard-CfC" else 1.4, color=PALETTE.get(lbl, "#4B5563"), label=lbl)
    ax0.set_title("(A) Broadband Gaussian Noise (7-Corpus Mean)", fontsize=9.5, fontweight="bold")
    ax0.set_xlabel("Noise Std (sigma)", fontsize=8.5)
    ax0.set_ylabel("Held-Out Test Macro-F1", fontsize=8.5)
    ax0.set_ylim(0.05, 0.98)
    ax0.legend(fontsize=7.2, loc="lower left")

    # Panel B: Ferromagnetic Bias across mag datasets (mHealth, PAMAP2, LARa, Opportunity)
    ax1 = axes[1]
    m_df = st[st["scenario"] == "mag_bias"].groupby(["model", "level"], as_index=False)["macro_f1"].mean()
    for m in models_show:
        sub = m_df[m_df["model"] == m].sort_values("level")
        lbl = _clean_label(m)
        ax1.plot(sub["level"], sub["macro_f1"], marker="s", lw=2.0 if m == "PhysGuard-CfC" else 1.4, color=PALETTE.get(lbl, "#4B5563"), label=lbl)
    ax1.set_title("(B) Ferromagnetic Hangar DC Bias (4 Mag Corpora)", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Magnetometer Bias (Delta B raw units)", fontsize=8.5)
    ax1.set_ylabel("Held-Out Test Macro-F1", fontsize=8.5)
    ax1.set_ylim(0.05, 0.98)
    ax1.legend(fontsize=7.2, loc="lower left")

    # Panel C: 50% BLE Zero-Fill vs ZOH vs 1-IMU Failure (all multi-body corpora mean)
    ax2 = axes[2]
    regimes = [("dropout_zero", 0.5, "50% BLE Zero-Fill"), ("dropout_zoh", 0.5, "50% BLE ZOH"), ("imu_drop_1", 1.0, "1-IMU Total Drop")]
    x = np.arange(len(regimes))
    w = 0.15
    for idx_m, m in enumerate(models_show):
        vals = []
        for sc, lv, _ in regimes:
            sub = st[(st["scenario"] == sc) & (st["level"] == lv) & (st["model"] == m)]["macro_f1"]
            vals.append(float(sub.mean()) if len(sub) else 0.0)
        lbl = _clean_label(m)
        ax2.bar(x + (idx_m - 2) * w, vals, width=w, color=PALETTE.get(lbl, "#4B5563"), edgecolor="#000000", lw=0.5, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[2] for r in regimes], fontsize=8.0)
    ax2.set_ylim(0.0, 0.98)
    ax2.set_ylabel("Mean Test Macro-F1", fontsize=8.5)
    ax2.set_title("(C) Wireless Dropout & Full Sensor Node Failure", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.2, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig3_v2_stress_resilience")


def plot_fig4_gate_and_ood() -> None:
    """Figure 4: Adaptive Reliability Gate alpha suppression & OOD/Fault Detection AUROC."""
    gd = pd.read_csv(RESULTS_V2_DIR / "v2_gate_diagnostics.csv")
    ood = pd.read_csv(RESULTS_V2_DIR / "v2_ood_fault_detection.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))

    ax0 = axes[0]
    g_sub = gd[(gd["level"] > 0) & gd["mean_alpha_clean_ch"].notna() & gd["mean_alpha_corrupted_ch"].notna()]
    scen_map = {"mag_bias": "Mag Bias", "imu_drop_1": "1-IMU Failure"}
    g_sub = g_sub[g_sub["scenario"].isin(scen_map.keys())].copy()
    g_sub["label"] = g_sub["dataset"] + " (" + g_sub["scenario"].map(scen_map) + ")"
    g_agg = g_sub.groupby("label", as_index=False)[["mean_alpha_clean_ch", "mean_alpha_corrupted_ch"]].mean()
    y = np.arange(len(g_agg))
    h = 0.34
    ax0.barh(y + h / 2, g_agg["mean_alpha_clean_ch"], height=h, color="#2D6A4F", edgecolor="#000000", lw=0.6, label="Healthy Channels Mean Alpha")
    ax0.barh(y - h / 2, g_agg["mean_alpha_corrupted_ch"], height=h, color="#B54A35", edgecolor="#000000", lw=0.6, label="Corrupted/Dropped Channels Mean Alpha")
    ax0.set_yticks(y)
    ax0.set_yticklabels(g_agg["label"], fontsize=7.6)
    ax0.set_xlim(0.0, 1.05)
    ax0.set_xlabel("Reliability Gate Weight alpha in (0, 1)", fontsize=8.5)
    ax0.set_title("(A) Runtime Gate Suppression on Compromised Channels", fontsize=9.5, fontweight="bold", pad=28)
    ax0.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)

    ax1 = axes[1]
    ood_mean = ood.groupby(["fault_scenario", "detector"], as_index=False)["auroc"].mean()
    # Simplify fault scenario labels cleanly
    def _clean_fault(s: str) -> str:
        if "sigma=0.50" in s:
            return "Noise (sigma=0.5)"
        if "sigma=1.00" in s:
            return "Noise (sigma=1.0)"
        if "DeltaB=30" in s:
            return "Mag Bias (30)"
        if "DeltaB=120" in s:
            return "Mag Bias (120)"
        if "1-IMU" in s:
            return "1-IMU Failure"
        return _clean_label(s)

    ood_mean["fshort"] = ood_mean["fault_scenario"].map(_clean_fault)
    ood_mean = ood_mean.groupby(["fshort", "detector"], as_index=False)["auroc"].mean()
    f_order = sorted(ood_mean["fshort"].unique())
    det_order = ["PhysGuard Combined Score", "Reliability Gate (1 - alpha)", "Predictive Entropy"]
    det_clrs = {"PhysGuard Combined Score": "#2D6A4F", "Reliability Gate (1 - alpha)": "#B07D1E", "Predictive Entropy": "#6B7280"}
    x = np.arange(len(f_order))
    w = 0.25
    for idx_d, det in enumerate(det_order):
        vals = [float(ood_mean[(ood_mean["fshort"] == f) & (ood_mean["detector"] == det)]["auroc"].mean()) for f in f_order]
        ax1.bar(x + (idx_d - 1) * w, vals, width=w, color=det_clrs[det], edgecolor="#000000", lw=0.6, label=det)
    ax1.set_xticks(x)
    ax1.set_xticklabels(f_order, fontsize=7.6, rotation=15)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Mean OOD / Fault Detection AUROC", fontsize=8.5)
    ax1.set_title("(B) Zero-Shot Sensor Fault Detection Across 7 Corpora", fontsize=9.5, fontweight="bold", pad=36)
    ax1.legend(fontsize=7.1, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)

    fig.tight_layout()
    _save_fig(fig, "fig4_reliability_gate_and_ood")


def plot_fig5_conformal_and_crc() -> None:
    """Figure 5: Split-Conformal Coverage/Set Size + Conformal Risk Control High-Risk FNR Guarantees."""
    cp = pd.read_csv(RESULTS_V2_DIR / "v2_conformal_prediction.csv")
    crc = pd.read_csv(RESULTS_V2_DIR / "v2_conformal_risk_control.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))

    # Left: Empirical Coverage vs Set Size (APS vs RAPS on PhysGuard-CfC & ModernTCN-lite)
    ax0 = axes[0]
    sub_cp = cp[cp["model"] == "PhysGuard-CfC"].groupby(["method", "alpha"], as_index=False)[["target_coverage", "empirical_coverage", "avg_set_size"]].mean()
    for meth, clr, mk in [("APS", "#7A283B", "o"), ("RAPS", "#2D6A4F", "s")]:
        ms = sub_cp[sub_cp["method"] == meth].sort_values("target_coverage")
        ax0.plot(ms["target_coverage"], ms["empirical_coverage"], marker=mk, lw=2.0, color=clr, label=f"{meth} Empirical Coverage")
        for r in ms.itertuples(index=False):
            ax0.annotate(f"sz={r.avg_set_size:.2f}", (r.target_coverage, r.empirical_coverage), textcoords="offset points", xytext=(0, 8 if meth == "APS" else -14), ha="center", fontsize=7.5, color=clr)
    ax0.plot([0.84, 0.96], [0.84, 0.96], "k--", lw=1.0, label="Exact Guarantee y = 1 - alpha")
    ax0.set_xlim(0.84, 0.96)
    ax0.set_ylim(0.82, 1.00)
    ax0.set_xlabel("Target Coverage (1 - alpha)", fontsize=8.5)
    ax0.set_ylabel("Mean Empirical Test Coverage", fontsize=8.5)
    ax0.set_title("(A) Split-Conformal Coverage & Set Size (PhysGuard-CfC)", fontsize=9.5, fontweight="bold")
    ax0.legend(fontsize=7.6, loc="lower right")

    # Right: Two-Tier Conformal Risk Control (CRC-Trigger) High-Risk REBA FNR vs Strategy
    ax1 = axes[1]
    sub_crc = crc[crc["model"] == "PhysGuard-CfC"].groupby("strategy", as_index=False)[["high_risk_fnr", "high_risk_fpr", "avg_set_size"]].mean()
    # Prefer CRC-Trigger rows if present, fallback to legacy CRC label
    if any(sub_crc["strategy"].str.startswith("CRC-Trigger")):
        strat_order = ["Calibrated Argmax", "Selective Deferral (20%)", "CRC-Trigger (alpha=0.05)", "CRC-Trigger (alpha=0.02)", "CRC-Trigger (alpha=0.01)"]
        x_lbls = ["Calibrated\nArgmax", "Selective\nDefer (20%)", "CRC-Trig.\nα = 0.05", "CRC-Trig.\nα = 0.02", "CRC-Trig.\nα = 0.01"]
    else:
        strat_order = ["Calibrated Argmax", "Selective Deferral (20%)", "CRC (alpha=0.05)", "CRC (alpha=0.02)", "CRC (alpha=0.01)"]
        x_lbls = ["Calibrated\nArgmax", "Selective\nDefer (20%)", "CRC\nα = 0.05", "CRC\nα = 0.02", "CRC\nα = 0.01"]
    sub_crc = sub_crc[sub_crc["strategy"].isin(strat_order)].copy()
    sub_crc["strategy"] = pd.Categorical(sub_crc["strategy"], categories=strat_order, ordered=True)
    sub_crc = sub_crc.sort_values("strategy")
    clrs = ["#B54A35", "#B07D1E", "#6B7280", "#4B5563", "#2D6A4F"]
    x = np.arange(len(sub_crc))
    bars = ax1.bar(x, sub_crc["high_risk_fnr"] * 100.0, color=clrs, edgecolor="#000000", lw=0.7, width=0.55)
    for bar, sz, fpr in zip(bars, sub_crc["avg_set_size"], sub_crc["high_risk_fpr"]):
        h_val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.4, f"{h_val:.2f}%\n(sz={sz:.2f})\nFPR {fpr*100:.1f}%", ha="center", va="bottom", fontsize=6.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls, fontsize=7.8)
    ax1.set_ylim(0.0, max(16.0, float((sub_crc["high_risk_fnr"] * 100.0).max()) * 1.40))
    ax1.set_ylabel("Mean High-Risk REBA False-Negative Rate (%)", fontsize=8.5)
    ax1.set_title("(B) Finite-Sample Conformal Risk Control (7-Corpus Mean)", fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig5_conformal_risk_control")


def plot_fig6_industrial_ergonomics() -> None:
    """Figure 6: Industrial & Multi-Body REBA Risk Tier QWK and Cumulative Exposure Error."""
    ergo = pd.read_csv(RESULTS_V2_DIR / "v2_industrial_ergonomics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.7))

    ds_show = ["LARa", "Skoda", "Opportunity", "PAMAP2", "mHealth"]
    models_show = ["PhysGuard-CfC", "ModernTCNLite", "TinyHAR", "RandomForest"]
    x = np.arange(len(ds_show))
    w = 0.18

    for ax, metric, title, ylab in [
        (axes[0], "reba_qwk", "(A) Post-Classification REBA Quadratic Weighted Kappa", "REBA Quadratic Weighted Kappa"),
        (axes[1], "cum_exposure_error_pct", "(B) Shift Cumulative REBA-Minute Exposure Error", "Cumulative Exposure Error (%)"),
    ]:
        max_v = 0.0
        for i, m in enumerate(models_show):
            vals = []
            for ds in ds_show:
                s = ergo[(ergo["dataset"] == ds) & (ergo["model"] == m)][metric]
                vals.append(float(s.iloc[0]) if len(s) else 0.0)
            max_v = max(max_v, max(vals))
            lbl = _clean_label(m)
            bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=PALETTE.get(lbl, "#4B5563"), edgecolor="#000000", lw=0.6, label=lbl)
            if "Error" in title:
                ax.bar_label(bars, fmt="%.2f%%", fontsize=6.0, padding=2, rotation=90)
        if "Error" in title:
            ax.set_ylim(0.0, max(12.0, max_v * 1.32))
        else:
            ax.set_ylim(0.0, 1.08)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_show, fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=7.4, loc="upper right" if "Error" in title else "lower right")

    fig.tight_layout()
    _save_fig(fig, "fig6_industrial_ergonomics_reba")


def plot_fig7_edge_int8_pareto() -> None:
    """Figure 7: INT8 Flash Footprint vs Accuracy & Cortex-M4/M7 SRAM/Flash Envelope."""
    eq = pd.read_csv(RESULTS_V2_DIR / "v2_edge_quantization.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))

    # Left: MCU INT8 Flash KB vs INT8 Macro-F1 across neural models on Industrial/Multi-body mean
    ax0 = axes[0]
    g = eq.groupby("model", as_index=False)[["mcu_flash_int8_kb", "total_int8_sram_kb", "int8_macro_f1", "delta_f1_int8", "macs"]].mean()
    for r in g.itertuples(index=False):
        lbl = _clean_label(r.model)
        clr = PALETTE.get(lbl, "#4B5563")
        sz = 140 if r.model == "PhysGuard-CfC" else 80
        mk = "*" if r.model == "PhysGuard-CfC" else "o"
        ax0.scatter(r.mcu_flash_int8_kb, r.int8_macro_f1, s=sz, marker=mk, color=clr, edgecolors="#000000", linewidths=0.8, zorder=4)
        dx, dy = (6, 4)
        if r.model == "AttendAndDiscriminate":
            dx, dy = (-12, -12)
        elif r.model == "BiLSTM":
            dx, dy = (-18, 7)
        elif r.model == "PhysGuard-CfC":
            dx, dy = (-10, -14)
        ax0.annotate(lbl, (r.mcu_flash_int8_kb, r.int8_macro_f1), textcoords="offset points", xytext=(dx, dy), fontsize=7.5, color="#000000")
    ax0.axvline(45.0, color="#2D6A4F", linestyle="--", lw=1.0, label="45 KB INT8 Target Cap")
    ax0.set_xscale("log")
    ax0.set_xlim(12.0, 220.0)
    ax0.set_xlabel("MCU INT8 Flash Footprint (KB, log scale)", fontsize=8.5)
    ax0.set_ylabel("Mean INT8 Quantized Macro-F1 (7 Corpora)", fontsize=8.5)
    ax0.set_title("(A) INT8 Accuracy vs Embedded Flash Footprint", fontsize=9.5, fontweight="bold")
    ax0.legend(fontsize=7.6, loc="lower right")

    # Right: Total INT8 Deployment SRAM (Weights + Peak Activations) vs ARM Cortex-M4 256 KB Limit
    ax1 = axes[1]
    g_s = g.sort_values("total_int8_sram_kb")
    y = np.arange(len(g_s))
    clrs = [PALETTE.get(_clean_label(m), "#4B5563") for m in g_s["model"]]
    ax1.barh(y, g_s["total_int8_sram_kb"], color=clrs, edgecolor="#000000", lw=0.6)
    ax1.axvline(200.0, color="#B54A35", linestyle="--", lw=1.2, label="ARM Cortex-M4 Safe Budget (200 / 256 KB)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([_clean_label(m) for m in g_s["model"]], fontsize=7.8)
    ax1.set_xlabel("Mean INT8 Runtime SRAM (Weights + 2x Peak Act, KB)", fontsize=8.5)
    ax1.set_title("(B) ARM Cortex-M4/M7 SRAM Deployment Envelope", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    _save_fig(fig, "fig7_edge_int8_pareto")


def plot_fig8_overall_ranks() -> None:
    """Figure 8: Average Rank Across Clean, Stressed & Industrial Regimes."""
    main_df = pd.read_csv(RESULTS_V2_DIR / "v2_main_benchmark.csv")
    st_df = pd.read_csv(RESULTS_V2_DIR / "v2_stress_test.csv")

    models_show = ["PhysGuard-CfC", "ModernTCNLite", "HARTLite", "TinyHAR", "AttendAndDiscriminate", "BiLSTM", "RandomForest", "ExtraTrees"]
    regimes = {
        "Clean Locked (7 Corpora)": main_df[main_df["model"].isin(models_show)].groupby(["dataset", "model"])["macro_f1"].mean(),
        "Gaussian sigma=1.0": st_df[(st_df["scenario"] == "gaussian_noise") & (st_df["level"] == 1.0) & st_df["model"].isin(models_show)].groupby(["dataset", "model"])["macro_f1"].mean(),
        "Mag Bias DeltaB=120": st_df[(st_df["scenario"] == "mag_bias") & (st_df["level"] == 120.0) & st_df["model"].isin(models_show)].groupby(["dataset", "model"])["macro_f1"].mean(),
        "1-IMU Full Dropout": st_df[(st_df["scenario"] == "imu_drop_1") & (st_df["level"] == 1.0) & st_df["model"].isin(models_show)].groupby(["dataset", "model"])["macro_f1"].mean(),
    }

    rank_rows = []
    for reg_name, ser in regimes.items():
        df_r = ser.unstack("model")
        ranks = df_r.rank(axis=1, ascending=False).mean(axis=0)
        for m in models_show:
            rank_rows.append({"regime": reg_name, "model": _clean_label(m), "mean_rank": float(ranks.get(m, np.nan))})
    rdf = pd.DataFrame(rank_rows)

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(len(regimes))
    reg_list = list(regimes.keys())
    w = 0.095
    for i, m in enumerate(models_show):
        lbl = _clean_label(m)
        vals = [float(rdf[(rdf["regime"] == rg) & (rdf["model"] == lbl)]["mean_rank"].iloc[0]) for rg in reg_list]
        ax.bar(x + (i - (len(models_show) - 1) / 2) * w, vals, width=w, color=PALETTE.get(lbl, "#4B5563"), edgecolor="#000000", lw=0.5, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_list, fontsize=8.5)
    ax.set_ylim(0.0, len(models_show) + 0.8)
    ax.set_ylabel("Mean Friedman Rank Across Datasets (1 = Best)", fontsize=8.8)
    ax.set_title("Cross-Regime Model Ranking: Clean vs Industrial Sensor Perturbations (Lower is Better)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right", ncol=4)
    fig.tight_layout()
    _save_fig(fig, "fig8_overall_ranks_summary")


def main() -> None:
    _configure_style()
    print("=== Generating Stage 6 Journal Figures (600 DPI PNG + Vector PDF) ===")
    plot_fig1_architecture()
    plot_fig2_ablation_and_cv()
    plot_fig3_stress_resilience()
    plot_fig4_gate_and_ood()
    plot_fig5_conformal_and_crc()
    plot_fig6_industrial_ergonomics()
    plot_fig7_edge_int8_pareto()
    plot_fig8_overall_ranks()
    print("\nAll 8 V2 figures generated and audited cleanly (0 underscores, 0 Phase tags).")


if __name__ == "__main__":
    main()
