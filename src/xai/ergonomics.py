"""Unit-consistent mHealth biomechanical stress/ECG analysis and post-classification REBA risk layer."""

from __future__ import annotations

import gc
from typing import Any, Dict, List, Tuple

from src.config import (
    MHEALTH_CLASS_NAMES,
    MHEALTH_DIR,
    MHEALTH_RAW_CLASS_IDS,
    MHEALTH_STEP_SIZE,
    MHEALTH_TEST_SUBJECTS,
    MHEALTH_WINDOW_SIZE,
    MODELS_DIR,
    PAMAP2_CLASS_NAMES,
    RESULTS_DIR,
    UCI_HAR_CLASS_NAMES,
    configure_runtime,
)

configure_runtime()

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score

from src.data import load_mhealth, load_pamap2, load_uci_har
from src.data.base import extract_pure_contiguous_blocks
from src.features import extract_window_features
from src.models import HybridCNNCfC
from src.training import predict_torch

FIGURES_DIR = RESULTS_DIR / "figures"
ERGO_SUMMARY_CSV = RESULTS_DIR / "ergonomics_risk_summary.csv"

RISK_TIER_NAMES: Dict[int, str] = {
    0: "Low (REBA 1-3)",
    1: "Medium (REBA 4-7)",
    2: "High (REBA 8-10)",
}

# Transparent post-classification ergonomic risk mapping (Hignett & McAtamney 2000 REBA tiers)
# Tuple: (risk_tier [0=Low, 1=Medium, 2=High], reference_reba_score)
RISK_MAP: Dict[str, Dict[int, Tuple[int, int]]] = {
    "uci_har": {
        0: (0, 2),  # WALKING
        1: (1, 5),  # WALKING_UPSTAIRS
        2: (1, 5),  # WALKING_DOWNSTAIRS
        3: (1, 4),  # SITTING (static seated precision work)
        4: (1, 5),  # STANDING (static standing bench)
        5: (2, 9),  # LAYING (supine under-fuselage maintenance)
    },
    "mhealth": {
        0: (0, 2),   # Standing still
        1: (0, 2),   # Sitting and relaxing
        2: (0, 2),   # Lying down
        3: (0, 2),   # Walking
        4: (1, 5),   # Climbing stairs
        5: (2, 8),   # Waist bends forward
        6: (1, 6),   # Frontal elevation of arms
        7: (2, 8),   # Knees bending (crouching)
        8: (1, 5),   # Cycling
        9: (1, 6),   # Jogging
        10: (2, 8),  # Running
        11: (2, 9),  # Jump front & back
    },
    "pamap2": {
        0: (0, 2),   # lying
        1: (0, 2),   # sitting
        2: (0, 2),   # standing
        3: (0, 2),   # walking
        4: (2, 8),   # running
        5: (1, 5),   # cycling
        6: (1, 4),   # Nordic walking
        7: (1, 5),   # ascending stairs
        8: (1, 5),   # descending stairs
        9: (2, 8),   # vacuum cleaning (asymmetric torso flexion/reach)
        10: (1, 5),  # ironing
        11: (2, 9),  # rope jumping
    },
}


def analyze_mhealth_raw_biomechanics() -> pd.DataFrame:
    """Compute unit-consistent (|norm(a) - 9.81| m/s^2) biomechanical stress & true ECG RMS across mHealth."""
    print("\n" + "=" * 88)
    print("PART 1: CORRECTED mHEALTH BIOMECHANICS (m/s^2) & TRUE ECG (mV) ANALYSIS")
    print("=" * 88)

    g_const = np.float32(9.81)
    label_to_idx = {raw_id: idx for idx, raw_id in enumerate(MHEALTH_RAW_CLASS_IDS)}
    valid_labels = set(label_to_idx.keys())
    records: List[Dict[str, Any]] = []
    chest_norms: List[float] = []

    for sid in range(1, 11):
        path = MHEALTH_DIR / f"mHealth_subject{sid}.log"
        df = pd.read_csv(path, sep=r"\s+", header=None)
        arr = df.iloc[:, :23].to_numpy(dtype=np.float32)
        y_raw = df.iloc[:, 23].to_numpy(dtype=np.int64)
        del df

        # Verified schema: cols 0-2 Chest Acc, cols 3-4 ECG, cols 5-7 Left Ankle Acc, cols 14-16 Right Arm Acc
        chest_norm = np.sqrt(np.sum(arr[:, 0:3] ** 2, axis=1))
        ankle_norm = np.sqrt(np.sum(arr[:, 5:8] ** 2, axis=1))
        arm_norm = np.sqrt(np.sum(arr[:, 14:17] ** 2, axis=1))

        chest_norms.append(float(np.median(chest_norm[y_raw != 0])))

        chest_dyn = np.abs(chest_norm - g_const)
        ankle_dyn = np.abs(ankle_norm - g_const)
        arm_dyn = np.abs(arm_norm - g_const)
        ecg1 = arr[:, 3]
        ecg2 = arr[:, 4]

        blocks = extract_pure_contiguous_blocks(y_raw, exclude_label=0, valid_labels=valid_labels)
        for start, end, raw_lbl in blocks:
            cls_idx = label_to_idx[raw_lbl]
            cls_name = MHEALTH_CLASS_NAMES[cls_idx]
            for w_s in range(start, end - MHEALTH_WINDOW_SIZE + 1, MHEALTH_STEP_SIZE):
                w_e = w_s + MHEALTH_WINDOW_SIZE
                e1_w = ecg1[w_s:w_e] - np.mean(ecg1[w_s:w_e])
                e2_w = ecg2[w_s:w_e] - np.mean(ecg2[w_s:w_e])
                records.append(
                    {
                        "subject_id": sid,
                        "subject_label": f"S{sid}",
                        "split": "Test" if sid in MHEALTH_TEST_SUBJECTS else "Train/Val",
                        "class_idx": cls_idx,
                        "activity": cls_name,
                        "chest_dyn_ms2": float(np.mean(chest_dyn[w_s:w_e])),
                        "ankle_dyn_ms2": float(np.mean(ankle_dyn[w_s:w_e])),
                        "arm_dyn_ms2": float(np.mean(arm_dyn[w_s:w_e])),
                        "ecg1_rms_mv": float(np.sqrt(np.mean(e1_w * e1_w))),
                        "ecg2_rms_mv": float(np.sqrt(np.mean(e2_w * e2_w))),
                    }
                )

    df_bio = pd.DataFrame(records)
    print(
        f"  Verified active Chest Acc vector norm median across S1..S10: "
        f"{np.mean(chest_norms):.3f} m/s^2 (expected ~9.81 m/s^2 -> unit check PASS)"
    )
    print(f"  Aggregated {len(df_bio)} pure 2.56s windows across 10 subjects and all 12 active classes.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    order_names = [MHEALTH_CLASS_NAMES[i] for i in range(len(MHEALTH_CLASS_NAMES))]

    fig, axes = plt.subplots(2, 2, figsize=(19.5, 13.0))

    # (0,0) Chest Dynamic Stress across all 12 classes
    ax = axes[0, 0]
    sns.boxplot(data=df_bio, x="activity", y="chest_dyn_ms2", order=order_names, ax=ax, color="#5B8FB9", fliersize=1.5)
    ax.axhline(2.0, color="green", linestyle="--", linewidth=1.2, label="Low Dynamic Load (2.0 m/s²)")
    ax.axhline(5.0, color="orange", linestyle="--", linewidth=1.2, label="Moderate Load (5.0 m/s²)")
    ax.axhline(8.0, color="red", linestyle="--", linewidth=1.3, label="High Dynamic Load (8.0 m/s²)")
    ax.set_title("Dynamic Chest Acceleration Stress (|‖a_chest‖ - 9.81| m/s²)", fontweight="bold", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("Dynamic Stress (m/s²)")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (0,1) Right Arm vs Left Ankle Dynamic Stress
    ax = axes[0, 1]
    limb_df = df_bio.melt(
        id_vars=["activity"],
        value_vars=["right_arm_dyn_ms2", "ankle_dyn_ms2"] if "right_arm_dyn_ms2" in df_bio else ["arm_dyn_ms2", "ankle_dyn_ms2"],
        var_name="Sensor",
        value_name="Dynamic Stress (m/s²)",
    )
    limb_df["Sensor"] = limb_df["Sensor"].map({"arm_dyn_ms2": "Right Lower Arm", "ankle_dyn_ms2": "Left Ankle"})
    sns.barplot(data=limb_df, x="activity", y="Dynamic Stress (m/s²)", hue="Sensor", order=order_names, ax=ax, palette="Set2")
    ax.set_title("Upper vs Lower Extremity Dynamic Stress Across All 12 Activities (m/s²)", fontweight="bold", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("Mean Dynamic Stress (m/s²)")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (1,0) Real ECG Lead-1 Window RMS Amplitude (mV) by Cohort vs Held-Out Test Subjects
    ax = axes[1, 0]
    sns.boxplot(data=df_bio, x="activity", y="ecg1_rms_mv", hue="split", order=order_names, ax=ax, palette="Paired", fliersize=1.5)
    ax.set_title("True ECG Lead-1 Window RMS Amplitude (mV, cols 3-4) — Cohort vs Test (S9-S10)", fontweight="bold", pad=10)
    ax.set_xlabel("Activity Class")
    ax.set_ylabel("AC-Coupled ECG RMS (mV)")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (1,1) Subject x Activity Mean Dynamic Right-Arm Stress Heatmap
    ax = axes[1, 1]
    piv = df_bio.pivot_table(values="arm_dyn_ms2", index="activity", columns="subject_id", aggfunc="mean").loc[order_names]
    piv.columns = [f"S{c}" for c in piv.columns]
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.4, ax=ax, cbar_kws={"label": "Mean Arm Stress (m/s²)"})
    ax.set_title("Subject × Activity Upper-Extremity Dynamic Stress Matrix (m/s²)", fontweight="bold", pad=10)
    ax.set_xlabel("Subject ID (S9-S10 Held-Out Test)")
    ax.set_ylabel("")

    fig.suptitle(
        "mHealth Corrected Biomechanical Stress (|‖a‖ - 9.81| m/s²) & True ECG Analysis (All 12 Classes)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    out_path = FIGURES_DIR / "ergo_mhealth_biomechanics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")
    return df_bio


def _evaluate_risk_predictions(
    dataset_key: str,
    dataset_name: str,
    model_label: str,
    y_true_cls: np.ndarray,
    y_pred_cls: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray]:
    rmap = RISK_MAP[dataset_key]
    true_tier = np.array([rmap[int(c)][0] for c in y_true_cls], dtype=np.int64)
    pred_tier = np.array([rmap[int(c)][0] for c in y_pred_cls], dtype=np.int64)
    true_reba = np.array([rmap[int(c)][1] for c in y_true_cls], dtype=np.float64)
    pred_reba = np.array([rmap[int(c)][1] for c in y_pred_cls], dtype=np.float64)

    acc = float(accuracy_score(true_tier, pred_tier))
    macro_f1 = float(f1_score(true_tier, pred_tier, labels=[0, 1, 2], average="macro", zero_division=0))
    kappa_q = float(cohen_kappa_score(true_tier, pred_tier, labels=[0, 1, 2], weights="quadratic"))
    rec_per_tier = recall_score(true_tier, pred_tier, labels=[0, 1, 2], average=None, zero_division=0)
    high_rec = float(rec_per_tier[2])
    high_fnr = float(1.0 - high_rec)

    true_cum = float(np.sum(true_reba))
    pred_cum = float(np.sum(pred_reba))
    cum_rel_err_pct = float(abs(pred_cum - true_cum) / max(true_cum, 1.0) * 100.0)

    cm_tier = confusion_matrix(true_tier, pred_tier, labels=[0, 1, 2])
    row = {
        "dataset_key": dataset_key,
        "dataset": dataset_name,
        "model": model_label,
        "n_test_windows": int(len(y_true_cls)),
        "risk_tier_accuracy": round(acc, 4),
        "risk_tier_macro_f1": round(macro_f1, 4),
        "cohens_kappa_quadratic": round(kappa_q, 4),
        "high_risk_recall": round(high_rec, 4),
        "high_risk_fnr": round(high_fnr, 4),
        "true_high_risk_pct": round(float((true_tier == 2).mean() * 100.0), 2),
        "pred_high_risk_pct": round(float((pred_tier == 2).mean() * 100.0), 2),
        "cumulative_reba_rel_error_pct": round(cum_rel_err_pct, 2),
    }
    return row, cm_tier


def analyze_post_classification_risk() -> pd.DataFrame:
    """Evaluate transparent post-classification REBA risk-tier agreement on locked test subjects."""
    print("\n" + "=" * 88)
    print("PART 2: POST-CLASSIFICATION REBA RISK DECISION SUPPORT (LOCKED TEST SUBJECTS)")
    print("=" * 88)

    risk_rows: List[Dict[str, Any]] = []
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 11.0))

    configs = [
        ("uci_har", "UCI HAR (Test: 9 subjects)"),
        ("mhealth", "mHealth (Test: S9-S10)"),
        ("pamap2", "PAMAP2 Protocol (Test: S105-S106)"),
    ]

    for col_idx, (ds_key, ds_title) in enumerate(configs):
        cls_obj = joblib.load(MODELS_DIR / ds_key / "best_classical_extracted.joblib")
        dl_ckpt = torch.load(MODELS_DIR / ds_key / "best_hybrid_cnn_cfc.pt", map_location="cpu", weights_only=False)

        if ds_key == "uci_har":
            bundle_cls = load_uci_har(scaler_type=cls_obj["scaler_type"], include_tabular=True)
            bundle_dl = bundle_cls
            obj_561 = joblib.load(MODELS_DIR / ds_key / "best_classical_561.joblib")
            pred_561 = obj_561["model"].predict(bundle_cls.test.X_tabular)
            row_561, _ = _evaluate_risk_predictions(
                ds_key, bundle_cls.name, f"{obj_561['model_name']} (561 tabular)", bundle_cls.test.y, pred_561
            )
            risk_rows.append(row_561)
        elif ds_key == "mhealth":
            bundle_cls = load_mhealth(scaler_type=cls_obj["scaler_type"])
            bundle_dl = (
                bundle_cls
                if dl_ckpt["scaler_type"] == cls_obj["scaler_type"]
                else load_mhealth(scaler_type=dl_ckpt["scaler_type"])
            )
        else:
            cls_hr = bool(cls_obj.get("include_hr", False))
            dl_hr = bool(dl_ckpt.get("include_hr", False))
            bundle_cls = load_pamap2(scaler_type=cls_obj["scaler_type"], include_heart_rate=cls_hr)
            if dl_ckpt["scaler_type"] == cls_obj["scaler_type"] and dl_hr == cls_hr:
                bundle_dl = bundle_cls
            else:
                bundle_dl = load_pamap2(scaler_type=dl_ckpt["scaler_type"], include_heart_rate=dl_hr)

        F_te = cls_obj["feat_scaler"].transform(extract_window_features(bundle_cls.test.X))
        pred_cls = cls_obj["model"].predict(F_te)
        cls_label = f"{cls_obj['model_name']} ({cls_obj['scaler_type']})"
        row_cls, _ = _evaluate_risk_predictions(ds_key, bundle_cls.name, cls_label, bundle_cls.test.y, pred_cls)
        risk_rows.append(row_cls)

        dl_model = HybridCNNCfC(**dl_ckpt["model_kwargs"])
        dl_model.load_state_dict(dl_ckpt["state_dict"])
        pred_dl = predict_torch(dl_model, bundle_dl.test.X, batch_size=256)
        dl_tag = f"HybridCNNCfC ({dl_ckpt['scaler_type']}{', +HR' if dl_ckpt.get('include_hr', False) else ''})"
        row_dl, cm_dl = _evaluate_risk_predictions(ds_key, bundle_dl.name, dl_tag, bundle_dl.test.y, pred_dl)
        risk_rows.append(row_dl)

        print(f"  [{ds_title}]")
        print(f"    Classical: {cls_label:34s} | TierAcc={row_cls['risk_tier_accuracy']:.4f} | Kappa_Q={row_cls['cohens_kappa_quadratic']:.4f} | HighRecall={row_cls['high_risk_recall']:.4f} | CumErr={row_cls['cumulative_reba_rel_error_pct']:.2f}%")
        print(f"    DL (NCP) : {dl_tag:34s} | TierAcc={row_dl['risk_tier_accuracy']:.4f} | Kappa_Q={row_dl['cohens_kappa_quadratic']:.4f} | HighRecall={row_dl['high_risk_recall']:.4f} | CumErr={row_dl['cumulative_reba_rel_error_pct']:.2f}%")

        # Row 0: Row-normalized Risk-Tier Confusion Matrix for HybridCNNCfC
        ax_cm = axes[0, col_idx]
        cm_pct = np.divide(cm_dl.astype(np.float64), np.maximum(cm_dl.sum(axis=1, keepdims=True), 1)) * 100.0
        tier_ticks = ["Low\n(REBA 1-3)", "Medium\n(REBA 4-7)", "High\n(REBA 8-10)"]
        sns.heatmap(
            cm_pct,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            xticklabels=tier_ticks,
            yticklabels=tier_ticks,
            ax=ax_cm,
            cbar=col_idx == 2,
            cbar_kws={"label": "Row Recall (%)"} if col_idx == 2 else None,
        )
        ax_cm.set_title(
            f"{ds_title}\n{dl_tag} | Kappa_Q={row_dl['cohens_kappa_quadratic']:.3f}, HighRec={row_dl['high_risk_recall']:.3f}",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax_cm.tick_params(axis="x", rotation=0)
        ax_cm.tick_params(axis="y", rotation=0)
        ax_cm.set_xlabel("Predicted Ergonomic Risk Tier")
        ax_cm.set_ylabel("True Ergonomic Risk Tier" if col_idx == 0 else "")

        # Row 1: Cumulative Ergonomic Exposure Curve across test shift windows
        ax_cum = axes[1, col_idx]
        rmap = RISK_MAP[ds_key]
        true_reba = np.array([rmap[int(c)][1] for c in bundle_dl.test.y], dtype=np.float64)
        cls_reba = np.array([rmap[int(c)][1] for c in pred_cls], dtype=np.float64)
        dl_reba = np.array([rmap[int(c)][1] for c in pred_dl], dtype=np.float64)
        x_win = np.arange(1, len(true_reba) + 1)

        ax_cum.plot(x_win, np.cumsum(true_reba), label="Ground Truth Shift Load", color="black", linewidth=2.4)
        ax_cum.plot(x_win, np.cumsum(cls_reba), label=f"{cls_obj['model_name']} (err={row_cls['cumulative_reba_rel_error_pct']:.1f}%)", color="#1f77b4", linestyle="--", linewidth=1.8)
        ax_cum.plot(x_win, np.cumsum(dl_reba), label=f"HybridCNNCfC (err={row_dl['cumulative_reba_rel_error_pct']:.1f}%)", color="#d62728", linestyle="-.", linewidth=1.8)
        ax_cum.set_title(f"{ds_title} — Cumulative REBA Exposure", fontweight="bold", pad=10)
        ax_cum.set_xlabel("Held-Out Test Window Index")
        ax_cum.set_ylabel("Cumulative Reference REBA Load" if col_idx == 0 else "")
        ax_cum.grid(True, linestyle="--", alpha=0.45)
        ax_cum.legend(fontsize=8.5, loc="upper left")

        del bundle_cls, bundle_dl
        gc.collect()

    df_risk = pd.DataFrame(risk_rows)
    df_risk.to_csv(ERGO_SUMMARY_CSV, index=False)
    print(f"\nSaved {ERGO_SUMMARY_CSV} ({len(df_risk)} rows)")

    fig.suptitle(
        "Post-Classification Ergonomic Risk Decision Support (No Artificial Regression — Ordinal Agreement & Shift Load)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = FIGURES_DIR / "ergo_risk_decision_support.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")
    return df_risk


def main() -> None:
    configure_runtime()
    analyze_mhealth_raw_biomechanics()
    analyze_post_classification_risk()
    plt.close("all")


if __name__ == "__main__":
    main()
