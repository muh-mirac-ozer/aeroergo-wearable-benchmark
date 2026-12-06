"""Generate flat-vector IOP graphical abstract (Cover_Figure_MST) and Figure S4 (Cockpit Architecture)."""

from __future__ import annotations

from pathlib import Path

from src.config import RESULTS_DIR, configure_runtime

configure_runtime()

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
FIGURES_DIR = RESULTS_DIR / "figures"

INK = "#0F172A"
MUTED = "#334155"
BORDER = "#CBD5E1"
IOP_NAVY = "#1E3A5F"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#B91C1C"


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Cambria", "Times New Roman", "STIX Two Text", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.edgecolor": BORDER,
            "savefig.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    header_color: str,
    fill_color: str,
    header_text: str,
    bullets: list[str],
    metric_badge: str,
) -> None:
    # Outer flat card
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=fill_color,
        edgecolor=BORDER,
        linewidth=1.3,
        zorder=2,
    )
    ax.add_patch(card)

    # Header band
    hh = 0.088
    hdr = FancyBboxPatch(
        (x, y + h - hh),
        w,
        hh,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=header_color,
        edgecolor=header_color,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(hdr)
    # Square off bottom corners of header strip
    sq = FancyBboxPatch(
        (x, y + h - hh),
        w,
        0.025,
        boxstyle="square,pad=0.0",
        facecolor=header_color,
        edgecolor=header_color,
        linewidth=0.0,
        zorder=3,
    )
    ax.add_patch(sq)

    ax.text(
        x + w / 2.0,
        y + h - hh / 2.0,
        header_text,
        color="#FFFFFF",
        fontsize=10.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # Body bullets
    top_y = y + h - hh - 0.042
    line_step = 0.072
    for idx, line in enumerate(bullets):
        ax.text(
            x + 0.014,
            top_y - idx * line_step,
            line,
            color=INK,
            fontsize=8.6,
            ha="left",
            va="top",
            linespacing=1.22,
            zorder=4,
        )

    # Bottom metric badge inside card
    bh = 0.068
    badge = FancyBboxPatch(
        (x + 0.012, y + 0.016),
        w - 0.024,
        bh,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor="#FFFFFF",
        edgecolor=header_color,
        linewidth=1.1,
        zorder=3,
    )
    ax.add_patch(badge)
    ax.text(
        x + w / 2.0,
        y + 0.016 + bh / 2.0,
        metric_badge,
        color=header_color,
        fontsize=8.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )


def _draw_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = IOP_NAVY) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        linewidth=1.6,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)


def generate_cover_figure() -> tuple[Path, Path]:
    _configure_matplotlib_style()
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.0, 6.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_facecolor("#FFFFFF")

    # Top title banner
    ax.text(
        0.50,
        0.955,
        "End-to-End Subject-Disjoint Measurement, Stress Characterization, and Calibrated Risk Mapping",
        color=IOP_NAVY,
        fontsize=13.5,
        fontweight="bold",
        ha="center",
        va="top",
    )
    ax.text(
        0.50,
        0.905,
        "Unified Wearable Inertial & Physiological Pipeline Across Four Public Corpora (UCI HAR, mHealth, PAMAP2 Protocol, UCI HAPT)",
        color=MUTED,
        fontsize=9.6,
        ha="center",
        va="top",
    )

    # 4 horizontal chain cards
    card_w = 0.218
    gap = 0.026
    x_starts = [0.025 + i * (card_w + gap) for i in range(4)]
    card_y = 0.235
    card_h = 0.625

    cards = [
        (
            IOP_NAVY,
            "#F8FAFC",
            "1. Physical Audit &\nPure-Block Ingestion",
            [
                "• 4 corpora: UCI HAR, mHealth,\n  PAMAP2 Protocol, UCI HAPT",
                "• Zero subject overlap across\n  train / val / test splits",
                "• 100% pure-activity windows\n  (no cross-label mixing)",
                "• Schema & SI check: $\\|\\mathbf{a}\\|_2\\approx 9.81$\n  $\\mathrm{m\\,s^{-2}}$; AC-coupled ECG",
                "• Train-only Standard / Robust\n  scalers + causal HR (+HR)",
            ],
            "Zero Leakage | SI Verified",
        ),
        (
            TEAL,
            "#F0FDFA",
            "2. Subject-Disjoint Models\n& B=1 Edge Profiling",
            [
                "• 12 models: Tree / Linear, LSTM,\n  GRU, DeepConvLSTM, TinyHAR,\n  and HybridCNNCfC",
                "• Single-thread ($n_{\\mathrm{jobs}}=1$) pinned\n  $B=1$ timing: $\\Delta t_{\\mathrm{pred}}\\leq\\Delta t_{\\mathrm{e2e}}$",
                "• Footprint span: 106 KB (CfC)\n  to 76.4 MB (ExtraTrees)",
                "• Regime trade-off: UCI HAR CfC\n  0.9241; mHealth/PAMAP2 Trees",
            ],
            "106 KB – 76 MB | 0.02 – 5.17 ms",
        ),
        (
            AMBER,
            "#FFFBEB",
            "3. Cross-SHAP & Field\nPerturbation Stress",
            [
                r"• TreeSHAP vs GradientShap" + "\n  rank concordance $\\rho=0.64\\text{–}0.88$",
                "• Gaussian $\\sigma=1.0$ flips ranks:\n  Trees 0.05–0.25 vs CfC/LSTM",
                "• 50% BLE dropout: receiver ZOH\n  bounds Macro-F1 drop < 0.04",
                r"• Mag bias ($\Delta B=120$): 27.7–37.0%" + "\n  mag-reliant CNNs drop 0.05–0.22",
                "• Causal Mag pruning lifts PAMAP2\n  MinRec: 0.275 → 0.621",
            ],
            "Rank Inversion | ZOH < 0.04 Drop",
        ),
        (
            CRIMSON,
            "#FEF2F2",
            "4. Val-Only Calibration &\nSelective REBA Mapping",
            [
                "• Temp. scaling ($T_{\\mathrm{val}}$ on $S_{\\mathrm{va}}$)\n  cuts ECE & Brier in 9/9 pairs",
                "• Post-classification discrete REBA\n  map $r(c)\\in[1,10]$, 3 risk tiers",
                "• Deferring 20% low-conf windows\n  slashes High-Risk REBA FNR",
                "• Causal hysteresis ($k=5$)\n  cuts null FA 100% → 26.3%",
                "• Continuous UCI HAPT test:\n  Transition-6 MinRec 0.4935",
            ],
            "9/9 ECE Drop | −58.6% to −96.7% FNR",
        ),
    ]

    for idx, (hc, fc, ht, blts, badge) in enumerate(cards):
        _draw_card(ax, x_starts[idx], card_y, card_w, card_h, hc, fc, ht, blts, badge)
        if idx < 3:
            _draw_arrow(
                ax,
                x_starts[idx] + card_w + 0.003,
                card_y + card_h / 2.0,
                x_starts[idx + 1] - 0.003,
                card_y + card_h / 2.0,
                color=IOP_NAVY,
            )

    # Bottom takeaway strip
    sum_box = FancyBboxPatch(
        (0.025, 0.04),
        0.950,
        0.155,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#F1F5F9",
        edgecolor=IOP_NAVY,
        linewidth=1.3,
        zorder=2,
    )
    ax.add_patch(sum_box)
    ax.text(
        0.040,
        0.165,
        "Operational Measurement Synthesis (No Single Universal Winner):",
        color=IOP_NAVY,
        fontsize=9.6,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=3,
    )
    ax.text(
        0.040,
        0.123,
        "Clean multi-IMU telemetry favors engineered tree ensembles (ExtraTrees 0.9991, RandomForest 0.9213), whereas edge footprint limits (106 KB) or noisy/irregular telemetry favor\n"
        "HybridCNNCfC/TinyHAR combined with ZOH packet hold, magnetometer-free arrays in ferromagnetic zones, validation temperature scaling, selective deferral, and $k=3\\text{–}5$ gating.",
        color=INK,
        fontsize=8.8,
        ha="left",
        va="top",
        linespacing=1.35,
        zorder=3,
    )

    out_png = SUBMISSION_DIR / "Cover_Figure_MST.png"
    out_pdf = SUBMISSION_DIR / "Cover_Figure_MST.pdf"
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(
        out_pdf,
        bbox_inches="tight",
        pad_inches=0.12,
        metadata={"Creator": "", "Producer": "", "Author": "", "Title": "Graphical Abstract"},
    )
    plt.close(fig)
    return out_png, out_pdf


def generate_cockpit_architecture() -> Path:
    _configure_matplotlib_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.5, 4.9), facecolor="#FFFFFF")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_facecolor("#FFFFFF")

    ax.text(
        0.50,
        0.96,
        "Live Occupational Health & Safety Telemetry Cockpit Architecture (src/app.py & src/cockpit_engine.py)",
        color=IOP_NAVY,
        fontsize=12.6,
        fontweight="bold",
        ha="center",
        va="top",
    )
    ax.text(
        0.50,
        0.902,
        "Deterministic Single-Window ($B = 1$) Causal Inference, Real-Time Perturbation Lab, and Auditable Shift REBA Ledger",
        color=MUTED,
        fontsize=9.2,
        ha="center",
        va="top",
    )

    # Top row: 3 horizontal stages
    boxes_top = [
        (
            0.03,
            0.555,
            0.27,
            0.275,
            IOP_NAVY,
            "#F8FAFC",
            "1. Raw Telemetry Ingestion",
            "• Held-out test subject replay\n  (UCI HAR, mHealth, PAMAP2)\n• Custom CSV / .log upload\n• Channel & physical schema audit\n• Dual-axis oscilloscope plots",
        ),
        (
            0.365,
            0.555,
            0.27,
            0.275,
            TEAL,
            "#F0FDFA",
            "2. Causal Inference Engine (B=1)",
            "• Train-only ChannelScaler & ZOH\n• Side-by-side Dual Mode:\n  HybridCNNCfC (raw) vs Trees ($\\Phi$)\n• Enforced $\\Delta t_{\\mathrm{pred}}\\leq\\Delta t_{\\mathrm{e2e}}$ timing",
        ),
        (
            0.70,
            0.555,
            0.27,
            0.275,
            CRIMSON,
            "#FEF2F2",
            "3. Calibration & REBA Mapping",
            "• Calibrated max-posterior check\n  against adjustable $\\tau$ threshold\n• Post-classification discrete REBA\n  score $r(c)$ & Low/Med/High tier\n• Incident flagging & CSV/JSON export",
        ),
    ]

    for x, y, w, h, hc, fc, title, body in boxes_top:
        card = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.012", facecolor=fc, edgecolor=BORDER, linewidth=1.3, zorder=2
        )
        ax.add_patch(card)
        hh = 0.072
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.0,rounding_size=0.010", facecolor=hc, edgecolor=hc, linewidth=1.0, zorder=3
        )
        ax.add_patch(hdr)
        ax.add_patch(
            FancyBboxPatch((x, y + h - hh), w, 0.02, boxstyle="square,pad=0.0", facecolor=hc, edgecolor=hc, linewidth=0.0, zorder=3)
        )
        ax.text(x + w / 2.0, y + h - hh / 2.0, title, color="#FFFFFF", fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(x + 0.014, y + h - hh - 0.020, body, color=INK, fontsize=8.4, ha="left", va="top", linespacing=1.34, zorder=4)

    _draw_arrow(ax, 0.305, 0.692, 0.360, 0.692, color=IOP_NAVY)
    _draw_arrow(ax, 0.640, 0.692, 0.695, 0.692, color=IOP_NAVY)

    # Vertical connector down to 4 interactive tabs
    _draw_arrow(ax, 0.500, 0.548, 0.500, 0.455, color=TEAL)

    # Bottom row: 4 Streamlit UI Tabs
    tab_w = 0.222
    tab_gap = 0.018
    tab_y = 0.055
    tab_h = 0.385
    tabs = [
        (
            IOP_NAVY,
            "Tab 1: Live Telemetry &\nInference Console",
            "• Multi-channel signal scopes\n  (Acc, Gyro, ECG, HR)\n• Activity posterior Top-5 bar\n  with deferral $\\tau$ threshold\n• Single-window p50 & KB KPIs",
        ),
        (
            CRIMSON,
            "Tab 2: Shift REBA Ledger &\nIncident Log",
            "• Cumulative shift load trajectory\n  (REBA-minutes vs elapsed time)\n• Low / Medium / High exposure %\n• Incident table ($\\mathrm{REBA}\\geq 8$,\n  $a_{\\mathrm{dyn}}>5\\;\\mathrm{m\\,s^{-2}}$, uncertain)",
        ),
        (
            AMBER,
            "Tab 3: Live Robustness &\nPerturbation Stress Lab",
            "• Real-time sliders: Gaussian\n  noise $\\sigma$, BLE dropout %,\n  Magnetometer bias $\\Delta B$\n• Clean vs perturbed label &\n  REBA risk-tier flip trace",
        ),
        (
            TEAL,
            "Tab 4: XAI Attribution &\nValidated Audit",
            "• Frozen SHAP anatomical & top-10\n  channel attribution bar plots\n• Accuracy–Latency Pareto chart\n• Mag pruning & 5-fold / 4-fold\n  CV + 3-seed stats tables",
        ),
    ]

    for idx, (tc, t_title, t_body) in enumerate(tabs):
        tx = 0.029 + idx * (tab_w + tab_gap)
        card = FancyBboxPatch(
            (tx, tab_y), tab_w, tab_h, boxstyle="round,pad=0.0,rounding_size=0.012", facecolor="#F8FAFC", edgecolor=tc, linewidth=1.3, zorder=2
        )
        ax.add_patch(card)
        thh = 0.092
        hdr = FancyBboxPatch(
            (tx, tab_y + tab_h - thh), tab_w, thh, boxstyle="round,pad=0.0,rounding_size=0.010", facecolor=tc, edgecolor=tc, linewidth=1.0, zorder=3
        )
        ax.add_patch(hdr)
        ax.add_patch(
            FancyBboxPatch((tx, tab_y + tab_h - thh), tab_w, 0.02, boxstyle="square,pad=0.0", facecolor=tc, edgecolor=tc, linewidth=0.0, zorder=3)
        )
        ax.text(tx + tab_w / 2.0, tab_y + tab_h - thh / 2.0, t_title, color="#FFFFFF", fontsize=9.1, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(tx + 0.012, tab_y + tab_h - thh - 0.024, t_body, color=INK, fontsize=8.3, ha="left", va="top", linespacing=1.34, zorder=4)

    out_s4 = FIGURES_DIR / "supplementary_cockpit_architecture.png"
    fig.savefig(out_s4, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_s4


def main() -> None:
    png_p, pdf_p = generate_cover_figure()
    s4_p = generate_cockpit_architecture()
    print(f"Generated Cover Figure PNG: {png_p} ({png_p.stat().st_size:,} bytes)")
    print(f"Generated Cover Figure PDF: {pdf_p} ({pdf_p.stat().st_size:,} bytes)")
    print(f"Generated Figure S4 PNG:    {s4_p} ({s4_p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
