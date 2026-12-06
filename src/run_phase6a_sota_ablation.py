"""Phase 6A: Architectural Component Ablation (CNN1D_GAP, CNN1D_GRU) & Lightweight SOTA Baselines (DeepConvLSTM, TinyHAR)."""

from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    configure_runtime,
)

configure_runtime()
import matplotlib.pyplot as plt
import seaborn as sns

from src.data import load_mhealth, load_pamap2, load_uci_har
from src.models import (
    CNN1D_GAP,
    CNN1D_GRU,
    DeepConvLSTM,
    HybridCNNCfC,
    TinyHAR,
)
from src.training import (
    compute_classification_metrics,
    count_torch_params,
    measure_torch_latency,
    predict_torch,
    set_seed,
    torch_model_size_kb,
    train_torch_model,
)

OUT_CSV = RESULTS_DIR / "phase6a_sota_ablation.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

ABLATION_MODELS: List[str] = ["CNN1D_GAP", "CNN1D_GRU", "DeepConvLSTM", "TinyHAR"]


def _build_ablation_model(model_name: str, in_channels: int, num_classes: int) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if model_name == "CNN1D_GAP":
        kwargs = {"in_channels": in_channels, "num_classes": num_classes, "dropout": 0.2}
        return CNN1D_GAP(**kwargs), kwargs
    if model_name == "CNN1D_GRU":
        kwargs = {"in_channels": in_channels, "num_classes": num_classes, "gru_hidden": 36, "dropout": 0.2}
        return CNN1D_GRU(**kwargs), kwargs
    if model_name == "DeepConvLSTM":
        kwargs = {"in_channels": in_channels, "num_classes": num_classes, "conv_channels": 32, "lstm_hidden": 48, "dropout": 0.25}
        return DeepConvLSTM(**kwargs), kwargs
    if model_name == "TinyHAR":
        kwargs = {"in_channels": in_channels, "num_classes": num_classes, "filter_num": 16, "dropout": 0.2}
        return TinyHAR(**kwargs), kwargs
    raise ValueError(f"Unknown Phase 6A model '{model_name}'")


def _exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Tuple[int, int, float]:
    """Compare pred_a vs pred_b (reference): n01 (A wrong, B right), n10 (A right, B wrong), exact two-sided p."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    n_disc = n01 + n10
    if n_disc == 0:
        return n01, n10, 1.0
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)
    return n01, n10, p_val


def _unscale_pool(X_scaled: np.ndarray, scaler, max_n: int = 300) -> np.ndarray:
    sub = X_scaled[:max_n]
    return np.ascontiguousarray(sub * scaler.scale_ + scaler.center_, dtype=np.float32)


def run_dataset_6a(
    dataset_key: str,
    bundle,
    ref_ckpt_path: Path,
    epochs: int,
    batch_size: int,
    patience: int,
) -> List[Dict[str, Any]]:
    print("\n" + "=" * 92)
    print(f"PHASE 6A: {bundle.name} (in_channels={len(bundle.channel_names)}, scaler={bundle.scaler_type}, weight=effective_number)")
    print("=" * 92)

    raw_pool = _unscale_pool(bundle.test.X, bundle.scaler)
    in_ch = len(bundle.channel_names)
    num_cls = bundle.num_classes
    rows: List[Dict[str, Any]] = []

    # 1. Load & evaluate reference HybridCNNCfC checkpoint on exact same test split
    ckpt_ref = torch.load(ref_ckpt_path, map_location="cpu", weights_only=False)
    ref_model = HybridCNNCfC(**ckpt_ref["model_kwargs"])
    ref_model.load_state_dict(ckpt_ref["state_dict"])
    ref_model.eval()
    ref_preds = predict_torch(ref_model, bundle.test.X, batch_size=256)
    ref_sum, _, _ = compute_classification_metrics(bundle.test.y, ref_preds, bundle.class_names)
    ref_lat = measure_torch_latency(ref_model, bundle.scaler, raw_pool)
    rows.append(
        {
            "dataset_key": dataset_key,
            "dataset": bundle.name,
            "model": "HybridCNNCfC (Ref)",
            "scaler": bundle.scaler_type,
            "include_hr": bool(bundle.metadata.get("include_heart_rate", False)),
            "weight_strategy": str(ckpt_ref.get("weight_strategy", "effective_number")),
            "val_macro_f1": round(float(ckpt_ref["val_macro_f1"]), 6),
            "accuracy": round(ref_sum["accuracy"], 6),
            "balanced_accuracy": round(ref_sum["balanced_accuracy"], 6),
            "macro_f1": round(ref_sum["macro_f1"], 6),
            "min_class_recall": round(ref_sum["min_class_recall"], 6),
            "latency_e2e_p50_ms": round(ref_lat["latency_e2e_p50_ms"], 4),
            "latency_pred_p50_ms": round(ref_lat["latency_pred_p50_ms"], 4),
            "num_params": count_torch_params(ref_model),
            "model_size_kb": round(torch_model_size_kb(ref_model), 2),
            "train_time_sec": 0.0,
            "best_epoch": int(ckpt_ref.get("best_epoch", 0)),
            "delta_vs_cfcn_f1": 0.0,
            "mcnemar_n01_ref_better": 0,
            "mcnemar_n10_cand_better": 0,
            "mcnemar_p_vs_cfcn": 1.0,
        }
    )
    print(
        f"  [REF] HybridCNNCfC | val_f1={float(ckpt_ref['val_macro_f1']):.4f} | "
        f"test_f1={ref_sum['macro_f1']:.4f} | min_rec={ref_sum['min_class_recall']:.4f} | "
        f"e2e_p50={ref_lat['latency_e2e_p50_ms']:.3f}ms | params={count_torch_params(ref_model)}"
    )

    out_dir = MODELS_DIR / dataset_key
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Train & evaluate the 4 architectural/SOTA baselines
    for model_name in ABLATION_MODELS:
        print(f"\n  -> Training {model_name} on {bundle.name}...")
        set_seed(RANDOM_SEED, num_threads=4)
        model, kwargs = _build_ablation_model(model_name, in_channels=in_ch, num_classes=num_cls)
        trained, tr_info = train_torch_model(
            model,
            bundle.train,
            bundle.val,
            num_classes=num_cls,
            weight_strategy="effective_number",
            epochs=epochs,
            batch_size=batch_size,
            lr=2e-3,
            patience=patience,
            seed=RANDOM_SEED,
        )
        preds = predict_torch(trained, bundle.test.X, batch_size=256)
        metrics_sum, _, _ = compute_classification_metrics(bundle.test.y, preds, bundle.class_names)
        lat = measure_torch_latency(trained, bundle.scaler, raw_pool)
        n_params = count_torch_params(trained)
        size_kb = torch_model_size_kb(trained)
        n01, n10, p_mc = _exact_mcnemar(bundle.test.y, preds, ref_preds)
        delta_f1 = metrics_sum["macro_f1"] - ref_sum["macro_f1"]

        ckpt_path = out_dir / f"phase6a_{model_name.lower()}.pt"
        torch.save(
            {
                "model_name": model_name,
                "model_class": model_name,
                "model_kwargs": kwargs,
                "state_dict": trained.state_dict(),
                "scaler_type": bundle.scaler_type,
                "scaler_center": bundle.scaler.center_,
                "scaler_scale": bundle.scaler.scale_,
                "channel_names": bundle.channel_names,
                "class_names": bundle.class_names,
                "include_hr": bool(bundle.metadata.get("include_heart_rate", False)),
                "weight_strategy": "effective_number",
                "val_macro_f1": float(tr_info["best_val_macro_f1"]),
                "best_epoch": int(tr_info["best_epoch"]),
                "test_metrics": metrics_sum,
            },
            ckpt_path,
        )

        rows.append(
            {
                "dataset_key": dataset_key,
                "dataset": bundle.name,
                "model": model_name,
                "scaler": bundle.scaler_type,
                "include_hr": bool(bundle.metadata.get("include_heart_rate", False)),
                "weight_strategy": "effective_number",
                "val_macro_f1": round(float(tr_info["best_val_macro_f1"]), 6),
                "accuracy": round(metrics_sum["accuracy"], 6),
                "balanced_accuracy": round(metrics_sum["balanced_accuracy"], 6),
                "macro_f1": round(metrics_sum["macro_f1"], 6),
                "min_class_recall": round(metrics_sum["min_class_recall"], 6),
                "latency_e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
                "latency_pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
                "num_params": n_params,
                "model_size_kb": round(size_kb, 2),
                "train_time_sec": round(tr_info["train_time_sec"], 2),
                "best_epoch": int(tr_info["best_epoch"]),
                "delta_vs_cfcn_f1": round(delta_f1, 6),
                "mcnemar_n01_ref_better": n01,
                "mcnemar_n10_cand_better": n10,
                "mcnemar_p_vs_cfcn": p_mc,
            }
        )
        print(
            f"  [DONE] {model_name} | val_f1={tr_info['best_val_macro_f1']:.4f} | "
            f"test_f1={metrics_sum['macro_f1']:.4f} ({delta_f1:+.4f} vs HybridCNNCfC, McNemar p={p_mc:.3e}) | "
            f"e2e_p50={lat['latency_e2e_p50_ms']:.3f}ms | params={n_params}"
        )
        del trained
        gc.collect()

    return rows


def plot_phase6a(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model_order = ["HybridCNNCfC (Ref)", "CNN1D_GAP", "CNN1D_GRU", "DeepConvLSTM", "TinyHAR"]
    ds_order = ["UCI_HAR", "mHealth", "PAMAP2_Protocol"]
    palette = {
        "HybridCNNCfC (Ref)": "#1D4ED8",
        "CNN1D_GAP": "#94A3B8",
        "CNN1D_GRU": "#0F766E",
        "DeepConvLSTM": "#B45309",
        "TinyHAR": "#334155",
    }

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 6.2))

    # Left: Held-out Test Macro-F1 across 3 datasets
    ax0 = axes[0]
    sns.barplot(
        data=df,
        x="dataset",
        y="macro_f1",
        hue="model",
        order=ds_order,
        hue_order=model_order,
        palette=palette,
        edgecolor="black",
        linewidth=0.6,
        ax=ax0,
    )
    ax0.set_title("Phase 6A: Architectural Component Ablation & SOTA Baselines (Macro-F1)", fontweight="bold", pad=10)
    ax0.set_xlabel("Dataset (Subject-Disjoint Held-Out Test)")
    ax0.set_ylabel("Test Macro-F1")
    ax0.set_ylim(0.55, 1.03)
    ax0.grid(axis="y", linestyle="--", alpha=0.45)
    ax0.legend(title="Architecture", fontsize=8.5, loc="lower right")
    for container in ax0.containers:
        ax0.bar_label(container, fmt="%.3f", fontsize=7.0, padding=2, rotation=90)

    # Right: Accuracy vs Latency & Params Pareto across Phase 6A models
    ax1 = axes[1]
    markers = {"UCI_HAR": "o", "mHealth": "s", "PAMAP2_Protocol": "^"}
    label_offsets = {
        ("UCI_HAR", "CNN1D_GAP"): (8, 14),
        ("UCI_HAR", "CNN1D_GRU"): (-46, -28),
        ("UCI_HAR", "DeepConvLSTM"): (12, -26),
        ("UCI_HAR", "TinyHAR"): (18, 16),
        ("UCI_HAR", "HybridCNNCfC (Ref)"): (-12, 14),
        ("mHealth", "CNN1D_GAP"): (-18, -24),
        ("mHealth", "CNN1D_GRU"): (-48, 18),
        ("mHealth", "DeepConvLSTM"): (12, 4),
        ("mHealth", "TinyHAR"): (12, -4),
        ("mHealth", "HybridCNNCfC (Ref)"): (14, 10),
        ("PAMAP2_Protocol", "CNN1D_GAP"): (10, -16),
        ("PAMAP2_Protocol", "CNN1D_GRU"): (-42, -22),
        ("PAMAP2_Protocol", "DeepConvLSTM"): (12, -18),
        ("PAMAP2_Protocol", "TinyHAR"): (12, 10),
        ("PAMAP2_Protocol", "HybridCNNCfC (Ref)"): (-22, -24),
    }
    for row in df.itertuples(index=False):
        clr = palette.get(row.model, "#475569")
        sz = np.clip(np.sqrt(row.num_params) * 0.9, 60, 420)
        ax1.scatter(
            row.latency_e2e_p50_ms,
            row.macro_f1,
            s=sz,
            color=clr,
            marker=markers[row.dataset],
            edgecolors="black",
            linewidths=0.7,
            alpha=0.88,
            zorder=3,
        )
        short_ds = row.dataset.replace("_Protocol", "").replace("_", "")
        short_m = row.model.replace(" (Ref)", "*")
        dx, dy = label_offsets.get((row.dataset, row.model), (8, 6 if "CfC" in short_m else -10))
        ax1.annotate(
            f"{short_m} ({short_ds})",
            (row.latency_e2e_p50_ms, row.macro_f1),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.0,
            alpha=0.92,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75, alpha=0.8),
            zorder=4,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.09, 10.5)
    ax1.set_title("Efficiency Pareto: Test Macro-F1 vs B=1 Latency (size ~ sqrt(Params))", fontweight="bold", pad=10)
    ax1.set_xlabel("End-to-End B=1 p50 Latency (ms, log scale)")
    ax1.set_ylabel("Test Macro-F1")
    ax1.set_ylim(0.55, 1.03)
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)

    # Custom dataset shape legend
    for ds, mk in markers.items():
        ax1.scatter([], [], marker=mk, color="#475569", edgecolors="black", s=80, label=ds)
    ax1.legend(title="Dataset Marker", fontsize=8.5, loc="lower left")

    fig.suptitle("Phase 6A: Isolating CfC Contribution Against CNN-Only, CNN-GRU, DeepConvLSTM & TinyHAR", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_fig = FIGURES_DIR / "phase6a_sota_ablation.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6A architectural ablation and Pareto plotting.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate phase6a_sota_ablation.png from existing CSV without retraining.")
    args = parser.parse_args()

    configure_runtime()
    if args.plot_only:
        df = pd.read_csv(OUT_CSV)
        assert len(df) == 15, f"Expected 15 rows in {OUT_CSV}, got {len(df)}"
        plot_phase6a(df)
        return

    set_seed(RANDOM_SEED, num_threads=4)
    all_rows: List[Dict[str, Any]] = []

    b_uci = load_uci_har(scaler_type="standard", include_tabular=False)
    all_rows.extend(
        run_dataset_6a(
            "uci_har", b_uci, MODELS_DIR / "uci_har" / "best_hybrid_cnn_cfc.pt", epochs=30, batch_size=128, patience=7
        )
    )
    del b_uci
    gc.collect()

    b_mh = load_mhealth(scaler_type="robust")
    all_rows.extend(
        run_dataset_6a(
            "mhealth", b_mh, MODELS_DIR / "mhealth" / "best_hybrid_cnn_cfc.pt", epochs=30, batch_size=128, patience=7
        )
    )
    del b_mh
    gc.collect()

    b_p2 = load_pamap2(scaler_type="standard", include_heart_rate=True)
    all_rows.extend(
        run_dataset_6a(
            "pamap2", b_p2, MODELS_DIR / "pamap2" / "best_hybrid_cnn_cfc_hr.pt", epochs=25, batch_size=256, patience=6
        )
    )
    del b_p2
    gc.collect()

    df = pd.DataFrame(all_rows)
    assert len(df) == 15, f"Expected 15 rows, got {len(df)}"
    assert int(df.isna().sum().sum()) == 0, "Unexpected NaNs in phase6a_sota_ablation.csv!"
    assert (df["latency_pred_p50_ms"] <= df["latency_e2e_p50_ms"]).all(), "pred > e2e latency detected!"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV} ({len(df)} rows, 0 NaNs, pred <= e2e PASS):")
    print(
        df[["dataset", "model", "val_macro_f1", "macro_f1", "min_class_recall", "latency_e2e_p50_ms", "num_params", "mcnemar_p_vs_cfcn"]]
        .to_string(index=False)
    )
    plot_phase6a(df)


if __name__ == "__main__":
    main()
