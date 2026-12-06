"""Phase 6B: Field & Aviation Hangar Sensor Corruption Stress Test (zero retraining, unscaled physical perturbations)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

from src.cockpit_engine import DATASET_SPECS, load_test_replay
from src.config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR, configure_runtime

configure_runtime()
import matplotlib.pyplot as plt
import seaborn as sns

from src.data import load_mhealth, load_pamap2, load_uci_har
from src.data.base import ChannelScaler
from src.features import extract_window_features
from src.models import (
    BaselineLSTM,
    CNN1D_GAP,
    CNN1D_GRU,
    DeepConvLSTM,
    HybridCNNCfC,
    TinyHAR,
)
from src.xai.ergonomics import RISK_MAP

OUT_CSV = RESULTS_DIR / "phase6b_stress_test.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

TORCH_CLASS_MAP = {
    "BaselineLSTM": BaselineLSTM,
    "HybridCNNCfC": HybridCNNCfC,
    "CNN1D_GAP": CNN1D_GAP,
    "CNN1D_GRU": CNN1D_GRU,
    "DeepConvLSTM": DeepConvLSTM,
    "TinyHAR": TinyHAR,
}


def _load_torch_entry(path: Path, label: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cls = TORCH_CLASS_MAP[str(ckpt["model_class"])]
    model = cls(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    sc = ChannelScaler(scaler_type=str(ckpt["scaler_type"]))
    sc.center_ = np.asarray(ckpt["scaler_center"], dtype=np.float32)
    sc.scale_ = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    return {
        "family": "dl",
        "label": label,
        "model": model,
        "in_channels": int(ckpt["model_kwargs"]["in_channels"]),
        "signal_scaler": sc,
        "feat_scaler": None,
    }


def _load_classical_entry(path: Path, label: str) -> Dict[str, Any]:
    obj = joblib.load(path)
    clf = obj["model"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    return {
        "family": "classical",
        "label": label,
        "model": clf,
        "in_channels": len(obj["channel_names"]),
        "signal_scaler": obj["signal_scaler"],
        "feat_scaler": obj["feat_scaler"],
    }


def _corrupt_windows(
    X_raw: np.ndarray,
    dataset_key: str,
    scenario: str,
    level: float,
    train_std: np.ndarray,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X_out = np.array(X_raw, dtype=np.float32, copy=True)

    if level == 0.0:
        return X_out

    if scenario == "gaussian_noise":
        noise = rng.normal(0.0, float(level), size=X_out.shape).astype(np.float32)
        X_out += noise * train_std[None, None, :]
        return X_out

    if scenario == "dropout_zero":
        # Zero-drop wireless packet loss across timesteps
        mask = rng.random(X_out.shape[:2]) < float(level)
        # Keep first timestep alive
        mask[:, 0] = False
        X_out[mask, :] = 0.0
        return X_out

    if scenario == "dropout_zoh":
        # Zero-Order Hold (BLE IMU packet freeze carrying previous sample forward)
        mask = rng.random(X_out.shape[:2]) < float(level)
        mask[:, 0] = False
        for t in range(1, X_out.shape[1]):
            dropped = mask[:, t]
            if dropped.any():
                X_out[dropped, t, :] = X_out[dropped, t - 1, :]
        return X_out

    if scenario == "mag_interference":
        # Aviation hangar ferromagnetic DC offset + asymmetric 3-axis distortion on magnetometer channels
        mag_cols = DATASET_SPECS[dataset_key]["mag_cols"]
        if not mag_cols:
            return X_out
        axis_mult = np.array([1.0, -0.7, 0.5], dtype=np.float32)
        for idx_m, col in enumerate(mag_cols):
            X_out[:, :, col] += np.float32(level) * axis_mult[idx_m % 3]
        return X_out

    if scenario == "irregular_dt":
        # Random sample skipping with causal hold simulating variable timestamp jitter (irregular delta-t)
        mask = rng.random(X_out.shape[:2]) < float(level)
        mask[:, 0] = False
        for t in range(1, X_out.shape[1]):
            skipped = mask[:, t]
            if skipped.any():
                X_out[skipped, t, :] = X_out[skipped, t - 1, :]
        return X_out

    raise ValueError(f"Unknown scenario '{scenario}'")


def _predict_entry(entry: Dict[str, Any], X_raw: np.ndarray, dataset_key: str) -> np.ndarray:
    in_ch = entry["in_channels"]
    if dataset_key == "pamap2" and in_ch == 27 and X_raw.shape[-1] == 28:
        X_in = np.ascontiguousarray(X_raw[:, :, 1:], dtype=np.float32)
    else:
        X_in = X_raw

    if entry["family"] == "dl":
        X_sc = entry["signal_scaler"].transform(X_in)
        preds = []
        model = entry["model"]
        model.eval()
        with torch.inference_mode():
            for s in range(0, len(X_sc), 256):
                logits = model(torch.from_numpy(X_sc[s : s + 256]))
                preds.append(torch.argmax(logits, dim=1).cpu().numpy())
        return np.concatenate(preds, axis=0)

    X_sc = entry["signal_scaler"].transform(X_in)
    feats = extract_window_features(X_sc)
    feats_sc = entry["feat_scaler"].transform(feats)
    return np.asarray(entry["model"].predict(feats_sc), dtype=np.int64)


def _compute_stress_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dataset_key: str,
    num_classes: int,
) -> Dict[str, float]:
    labels = list(range(num_classes))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    risk_lut = RISK_MAP[dataset_key]
    true_tiers = np.array([risk_lut[int(c)][0] for c in y_true], dtype=np.int64)
    pred_tiers = np.array([risk_lut[int(c)][0] for c in y_pred], dtype=np.int64)
    tier_acc = float(accuracy_score(true_tiers, pred_tiers))

    high_mask = true_tiers == 2
    if high_mask.any():
        high_recall = float(np.mean(pred_tiers[high_mask] == 2))
        high_fnr = 1.0 - high_recall
    else:
        high_recall = 1.0
        high_fnr = 0.0

    rec_per_cls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "min_class_recall": float(np.min(rec_per_cls)),
        "high_risk_reba_recall": high_recall,
        "high_risk_reba_fnr": high_fnr,
        "tier_accuracy": tier_acc,
    }


def _train_channel_std(dataset_key: str) -> np.ndarray:
    """Compute physical-unit train standard deviation per channel for normalized sigma injection."""
    if dataset_key == "uci_har":
        b = load_uci_har(scaler_type="standard", include_tabular=False)
    elif dataset_key == "mhealth":
        b = load_mhealth(scaler_type="standard")
    else:
        b = load_pamap2(scaler_type="standard", include_heart_rate=True)
    scale = np.asarray(b.scaler.scale_, dtype=np.float32)
    del b
    gc.collect()
    return scale


def run_stress_suite() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    datasets_cfg = [
        ("uci_har", "UCI_HAR"),
        ("mhealth", "mHealth"),
        ("pamap2", "PAMAP2_Protocol"),
    ]

    for dataset_key, ds_name in datasets_cfg:
        print("\n" + "=" * 92)
        print(f"PHASE 6B STRESS TEST: {ds_name}")
        print("=" * 92)

        replay = load_test_replay(dataset_key)
        X_raw = replay.X_raw
        y_true = replay.y_true
        assert y_true is not None
        num_cls = len(replay.class_names)
        train_std = _train_channel_std(dataset_key)

        d_dir = MODELS_DIR / dataset_key
        entries = [
            _load_torch_entry(d_dir / ("best_hybrid_cnn_cfc_hr.pt" if dataset_key == "pamap2" else "best_hybrid_cnn_cfc.pt"), "HybridCNNCfC"),
            _load_classical_entry(d_dir / "best_classical_extracted.joblib", "Best_Classical_ML"),
            _load_torch_entry(d_dir / "best_bilstm.pt", "BiLSTM"),
            _load_torch_entry(d_dir / "phase6a_cnn1d_gru.pt", "CNN1D_GRU"),
            _load_torch_entry(d_dir / "phase6a_tinyhar.pt", "TinyHAR"),
        ]

        scenarios: List[Tuple[str, List[float]]] = [
            ("gaussian_noise", [0.0, 0.25, 0.50, 1.00]),
            ("dropout_zero", [0.0, 0.10, 0.25, 0.50]),
            ("dropout_zoh", [0.0, 0.10, 0.25, 0.50]),
            ("irregular_dt", [0.0, 0.15, 0.30]),
        ]
        if DATASET_SPECS[dataset_key]["mag_cols"]:
            scenarios.append(("mag_interference", [0.0, 15.0, 30.0, 60.0, 120.0]))

        # Clean baseline cache per model
        clean_f1: Dict[str, float] = {}
        for ent in entries:
            yp0 = _predict_entry(ent, X_raw, dataset_key)
            m0 = _compute_stress_metrics(y_true, yp0, dataset_key, num_cls)
            clean_f1[ent["label"]] = m0["macro_f1"]

        for scenario, levels in scenarios:
            for lvl in levels:
                X_corr = _corrupt_windows(X_raw, dataset_key, scenario, lvl, train_std, seed=RANDOM_SEED)
                for ent in entries:
                    yp = _predict_entry(ent, X_corr, dataset_key)
                    m = _compute_stress_metrics(y_true, yp, dataset_key, num_cls)
                    delta = m["macro_f1"] - clean_f1[ent["label"]]
                    rows.append(
                        {
                            "dataset_key": dataset_key,
                            "dataset": ds_name,
                            "model": ent["label"],
                            "scenario": scenario,
                            "severity": float(lvl),
                            "macro_f1": round(m["macro_f1"], 6),
                            "delta_macro_f1_vs_clean": round(delta, 6),
                            "balanced_accuracy": round(m["balanced_accuracy"], 6),
                            "min_class_recall": round(m["min_class_recall"], 6),
                            "high_risk_reba_recall": round(m["high_risk_reba_recall"], 6),
                            "high_risk_reba_fnr": round(m["high_risk_reba_fnr"], 6),
                            "tier_accuracy": round(m["tier_accuracy"], 6),
                        }
                    )
            sub_print = [r for r in rows if r["dataset_key"] == dataset_key and r["scenario"] == scenario and r["severity"] == levels[-1]]
            msg = " | ".join(f"{r['model']}={r['macro_f1']:.3f} ({r['delta_macro_f1_vs_clean']:+.3f})" for r in sub_print)
            print(f"  [{scenario:16s} @ {levels[-1]:5.2f}] {msg}")

        del replay, X_raw, entries
        gc.collect()

    df = pd.DataFrame(rows)
    assert int(df.isna().sum().sum()) == 0, "Unexpected NaNs in phase6b_stress_test.csv!"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV} ({len(df)} rows, 0 NaNs)")
    return df


def plot_stress_curves(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    palette = {
        "HybridCNNCfC": "#1D4ED8",
        "Best_Classical_ML": "#B91C1C",
        "BiLSTM": "#B45309",
        "CNN1D_GRU": "#0F766E",
        "TinyHAR": "#334155",
    }
    scen_list = [
        ("gaussian_noise", "Gaussian Noise (sigma)"),
        ("dropout_zero", "Packet Drop (Zero-Fill)"),
        ("dropout_zoh", "BLE Freeze (Zero-Order Hold)"),
        ("mag_interference", "Hangar Ferromagnetic Bias"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(20.5, 13.0), sharey=True)
    ds_list = [("UCI_HAR", "UCI HAR"), ("mHealth", "mHealth"), ("PAMAP2_Protocol", "PAMAP2 Protocol")]

    for r_idx, (ds_csv, ds_title) in enumerate(ds_list):
        for c_idx, (sc_key, sc_title) in enumerate(scen_list):
            ax = axes[r_idx, c_idx]
            sub = df[(df["dataset"] == ds_csv) & (df["scenario"] == sc_key)]
            if sub.empty:
                ax.text(0.5, 0.5, "No Magnetometer\nin UCI HAR", ha="center", va="center", fontsize=10, color="#64748B")
                ax.set_title(f"{ds_title} — {sc_title}", fontsize=10, fontweight="bold")
                ax.grid(True, linestyle="--", alpha=0.35)
                continue
            for m_name, clr in palette.items():
                ms = sub[sub["model"] == m_name].sort_values("severity")
                if ms.empty:
                    continue
                ax.plot(
                    ms["severity"],
                    ms["macro_f1"],
                    marker="o",
                    linewidth=2.0 if m_name in ("HybridCNNCfC", "Best_Classical_ML") else 1.5,
                    markersize=5,
                    color=clr,
                    label=m_name,
                )
            ax.set_title(f"{ds_title} — {sc_title}", fontsize=10, fontweight="bold")
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, linestyle="--", alpha=0.45)
            if r_idx == 2:
                ax.set_xlabel("Corruption Severity")
            if c_idx == 0:
                ax.set_ylabel("Held-Out Test Macro-F1", fontweight="bold")
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Phase 6B: Field & Aviation Hangar Corruption Stress Test (Zero Retraining)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    out_fig = FIGURES_DIR / "phase6b_stress_curves.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    configure_runtime()
    df = run_stress_suite()
    plot_stress_curves(df)


if __name__ == "__main__":
    main()
