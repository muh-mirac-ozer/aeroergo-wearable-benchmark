"""Generate Phase 3 confusion matrices and ablation/Pareto figures using headless Agg backend."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    MHEALTH_CLASS_NAMES,
    PAMAP2_CLASS_NAMES,
    RESULTS_DIR,
    UCI_HAR_CLASS_NAMES,
    configure_runtime,
)

configure_runtime()
import matplotlib.pyplot as plt
import seaborn as sns

FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
SUMMARY_CSV = RESULTS_DIR / "benchmark_summary.csv"


def _plot_confusion_pair(
    dataset_key: str,
    title_prefix: str,
    class_names: Dict[int, str],
) -> None:
    npz_path = PREDICTIONS_DIR / f"{dataset_key}_winners.npz"
    if not npz_path.exists():
        print(f"  [WARN] Missing winner predictions for {dataset_key}: {npz_path}")
        return

    data = np.load(npz_path, allow_pickle=False)
    y_true = data["y_true"]
    cls_name = str(data["best_classical_name"])
    cls_pred = data["best_classical_pred"]
    dl_name = str(data["best_dl_name"])
    dl_pred = data["best_dl_pred"]

    panels = [
        (cls_pred, f"Best Classical: {cls_name}"),
        (dl_pred, f"Best Val DL: {dl_name}" if dataset_key == "uci_har" else f"Best Deep Learning: {dl_name}"),
    ]
    if dataset_key == "uci_har" and "best_ncp_pred" in data and "HybridCNNCfC" not in dl_name:
        ncp_name = str(data["best_ncp_name"])
        panels.append((data["best_ncp_pred"], f"Best Test DL: {ncp_name} (23.3K params)"))

    labels = list(range(len(class_names)))
    tick_names = [class_names[i] for i in labels]

    from sklearn.metrics import confusion_matrix, f1_score

    n_panels = len(panels)
    fig_w = 24.0 if n_panels == 3 else 18.5
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 8.0))
    for idx_ax, (ax, (pred, name)) in enumerate(zip(axes, panels)):
        cm = confusion_matrix(y_true, pred, labels=labels)
        row_sum = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm.astype(np.float64), np.maximum(row_sum, 1)) * 100.0
        macro_f1 = f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)
        sns.heatmap(
            cm_pct,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            xticklabels=tick_names,
            yticklabels=tick_names,
            ax=ax,
            cbar=idx_ax == n_panels - 1,
            cbar_kws={"label": "Row-Normalized Recall (%)"} if idx_ax == n_panels - 1 else None,
        )
        ax.set_title(f"{name}\nTest Macro-F1 = {macro_f1:.4f}", fontsize=10.5, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Class", fontweight="bold")
        ax.set_ylabel("True Class", fontweight="bold")
        ax.tick_params(axis="x", rotation=40)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")

    fig.suptitle(
        f"{title_prefix} — Held-Out Test Subject Confusion Matrices (%)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = FIGURES_DIR / f"cm_{dataset_key}_winners.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def _plot_weighting_ablation(df: pd.DataFrame) -> None:
    # Include both Group A (none, effective_number) and Group B (inverse, sqrt_inverse)
    sub = df[
        df["dataset"].isin(["mHealth", "PAMAP2_Protocol"])
        & (df["scaler"] == "standard")
        & (~df["include_hr"])
        & df["experiment_group"].isin(["A_main_benchmark", "B_weighting_ablation"])
    ].copy()
    if sub.empty:
        return

    # Keep only the 3 weighting-ablation model families per dataset
    strategy_order = ["none", "inverse", "sqrt_inverse", "effective_number"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)

    for row_idx, ds in enumerate(["mHealth", "PAMAP2_Protocol"]):
        ds_sub = sub[sub["dataset"] == ds]
        # Identify models that actually have all weighting strategies run
        counts = ds_sub.groupby("model")["weight_strategy"].nunique()
        ablation_models = counts[counts >= 3].index.tolist()
        ds_sub = ds_sub[ds_sub["model"].isin(ablation_models)]

        for col_idx, (metric, ylabel) in enumerate(
            [("macro_f1", "Test Macro-F1"), ("min_class_recall", "Worst-Class Recall")]
        ):
            ax = axes[row_idx, col_idx]
            sns.barplot(
                data=ds_sub,
                x="weight_strategy",
                y=metric,
                hue="model",
                order=strategy_order,
                ax=ax,
                palette="Set2",
            )
            ax.set_title(f"{ds} — {ylabel} by Weight Strategy", fontweight="bold")
            ax.set_xlabel("Class Weighting Strategy")
            ax.set_ylabel(ylabel)
            ax.set_ylim(0.0, 1.05)
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            ax.legend(title="Model", fontsize=8, loc="lower right")

    fig.suptitle("Single-Source Class Weighting Ablation (Zero Double Weighting)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = FIGURES_DIR / "ablation_weighting.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def _plot_scaler_and_hr_ablation(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left: Standard vs Robust (mHealth & PAMAP2, 27/23 ch, effective_number)
    sc_sub = df[
        df["dataset"].isin(["mHealth", "PAMAP2_Protocol"])
        & (~df["include_hr"])
        & (df["weight_strategy"] == "effective_number")
    ].copy()
    # Keep models evaluated under both scalers
    paired = sc_sub.groupby(["dataset", "model"])["scaler"].nunique()
    valid_pairs = paired[paired == 2].index
    sc_sub = sc_sub[sc_sub.set_index(["dataset", "model"]).index.isin(valid_pairs)].copy()
    sc_sub["label"] = sc_sub["dataset"].str.replace("_Protocol", "") + "\n" + sc_sub["model"]

    if not sc_sub.empty:
        sns.barplot(
            data=sc_sub,
            x="label",
            y="macro_f1",
            hue="scaler",
            hue_order=["standard", "robust"],
            ax=axes[0],
            palette="Paired",
        )
        axes[0].set_title("Scaler Ablation (Standard vs Robust, effective_number)", fontweight="bold")
        axes[0].set_xlabel("Dataset / Model")
        axes[0].set_ylabel("Test Macro-F1")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Right: PAMAP2 27 IMU vs 28 (+HR) (StandardScaler, effective_number)
    hr_sub = df[
        (df["dataset"] == "PAMAP2_Protocol")
        & (df["scaler"] == "standard")
        & (df["weight_strategy"] == "effective_number")
    ].copy()
    hr_paired = hr_sub.groupby("model")["include_hr"].nunique()
    hr_models = hr_paired[hr_paired == 2].index.tolist()
    hr_sub = hr_sub[hr_sub["model"].isin(hr_models)].copy()
    hr_sub["channels"] = np.where(hr_sub["include_hr"], "28 ch (+HR)", "27 IMU only")

    if not hr_sub.empty:
        sns.barplot(
            data=hr_sub,
            x="model",
            y="macro_f1",
            hue="channels",
            hue_order=["27 IMU only", "28 ch (+HR)"],
            ax=axes[1],
            palette="viridis",
        )
        axes[1].set_title("PAMAP2 Channel Ablation (27 IMU vs +HR, effective_number)", fontweight="bold")
        axes[1].set_xlabel("Model")
        axes[1].set_ylabel("Test Macro-F1")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    out_path = FIGURES_DIR / "ablation_scaler_hr.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def _plot_pareto_latency(df: pd.DataFrame) -> None:
    sub = df[
        (df["scaler"] == "standard")
        & (~df["include_hr"])
        & (df["weight_strategy"] == "effective_number")
    ].copy()
    if sub.empty:
        return

    datasets = ["UCI_HAR", "mHealth", "PAMAP2_Protocol"]
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4), sharey=True)

    # Spread text offsets cleanly across dense clusters so labels never collide
    offset_cycle = [
        (10, 10),
        (12, -14),
        (-12, 14),
        (-14, -14),
        (18, 2),
        (-18, 4),
        (6, 20),
        (6, -22),
    ]

    for ax, ds in zip(axes, datasets):
        ds_sub = sub[sub["dataset"] == ds].sort_values("latency_e2e_p50_ms").reset_index(drop=True)
        for rep, marker in [("raw_timeseries", "o"), ("extracted_features", "^"), ("official_561_tabular", "s")]:
            r_sub = ds_sub[ds_sub["representation"] == rep]
            if r_sub.empty:
                continue
            sizes = np.clip(np.sqrt(r_sub["model_size_kb"].values) * 14.0, 50.0, 480.0)
            ax.scatter(
                r_sub["latency_e2e_p50_ms"],
                r_sub["macro_f1"],
                s=sizes,
                alpha=0.82,
                marker=marker,
                edgecolors="black",
                linewidths=0.7,
                label=rep,
                zorder=3,
            )

        for idx_row, row in enumerate(ds_sub.itertuples(index=False)):
            dx, dy = offset_cycle[idx_row % len(offset_cycle)]
            ha = "left" if dx >= 0 else "right"
            short_rep = (
                "561" if row.representation == "official_561_tabular"
                else ("ext" if row.representation == "extracted_features" else "raw")
            )
            lbl_txt = f"{row.model} ({short_rep})" if ds == "UCI_HAR" else row.model
            ax.annotate(
                lbl_txt,
                (row.latency_e2e_p50_ms, row.macro_f1),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va="center",
                fontsize=7.3,
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7, alpha=0.75),
                zorder=4,
            )

        ax.set_xscale("log")
        x_min = max(1e-3, float(ds_sub["latency_e2e_p50_ms"].min()) * 0.35)
        x_max = float(ds_sub["latency_e2e_p50_ms"].max()) * 3.0
        ax.set_xlim(x_min, x_max)
        ax.set_title(f"{ds}", fontweight="bold", pad=10)
        ax.set_xlabel("End-to-End batch_size=1 p50 Latency (ms, log)")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="lower left")

    axes[0].set_ylabel("Test Macro-F1", fontweight="bold")
    axes[0].set_ylim(0.45, 1.07)
    fig.suptitle(
        "Accuracy vs Real-Time Latency Pareto (effective_number, StandardScaler; size ~ sqrt(KB))",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = FIGURES_DIR / "pareto_f1_vs_latency.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def main() -> None:
    configure_runtime()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Benchmark summary not found: {SUMMARY_CSV}")

    df = pd.read_csv(SUMMARY_CSV)
    print(f"Loaded {len(df)} benchmark rows from {SUMMARY_CSV}. Generating figures...")

    _plot_confusion_pair("uci_har", "UCI HAR", UCI_HAR_CLASS_NAMES)
    _plot_confusion_pair("mhealth", "mHealth", MHEALTH_CLASS_NAMES)
    _plot_confusion_pair("pamap2", "PAMAP2 Protocol", PAMAP2_CLASS_NAMES)
    _plot_weighting_ablation(df)
    _plot_scaler_and_hr_ablation(df)
    _plot_pareto_latency(df)
    plt.close("all")
    print("All Phase 3 figures generated successfully.")


if __name__ == "__main__":
    main()
