"""Stage 2 Component Ablation: Quantifying each PhysGuard-CfC innovation across industrial & multi-body corpora."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from src.models import HybridCNNCfC
from src.training.metrics import (
    compute_classification_metrics,
    count_torch_params,
    measure_torch_latency,
    torch_model_size_kb,
)
from src.training.trainer import predict_torch, set_seed, train_torch_model
from src.v2.datasets_industrial import load_v2_dataset
from src.v2.models.physguard_cfc import PhysGuardCfC
from src.v2.training_v2 import train_physguard_model

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"
OUT_ABLATION_CSV = RESULTS_V2_DIR / "v2_ablation.csv"


def _unscale_pool(X_scaled: np.ndarray, scaler, max_n: int = 300) -> np.ndarray:
    sub = X_scaled[:max_n]
    return np.ascontiguousarray(sub * scaler.scale_ + scaler.center_, dtype=np.float32)


def _apply_test_stress(X_scaled: np.ndarray, bundle, mode: str, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X_out = np.array(X_scaled, dtype=np.float32, copy=True)
    if mode == "clean":
        return X_out
    if mode == "gaussian_1.0":
        return X_out + rng.normal(0.0, 1.0, size=X_out.shape).astype(np.float32)
    if mode == "mag_bias_120":
        mag_idx = bundle.metadata.get("mag_indices", [])
        if not mag_idx:
            return X_out
        axis_mult = np.array([1.0, -0.7, 0.5], dtype=np.float32)
        for k, col in enumerate(mag_idx):
            raw_shift = np.float32(120.0) * axis_mult[k % 3]
            X_out[:, :, col] += raw_shift / np.float32(max(bundle.scaler.scale_[col], 1e-6))
        return X_out
    if mode == "imu_drop_1":
        imu_groups = bundle.metadata.get("imu_groups", {})
        if not imu_groups:
            return X_out
        first_node = next(iter(imu_groups.keys()))
        cols = imu_groups[first_node]
        X_out[:, :, cols] = 0.0
        return X_out
    raise ValueError(mode)


def main() -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    datasets = ["lara", "skoda", "opportunity", "pamap2", "mhealth"]
    rows: List[Dict[str, Any]] = []

    variants = [
        "(a) HybridCNNCfC (V1)",
        "(b) + Channel-Decoupled Multi-Scale",
        "(c) + Reliability Gate & AC-Mag",
        "(d) + Perturbation Consistency (Full PhysGuard-CfC)",
    ]

    for ds_key in datasets:
        bundle = load_v2_dataset(ds_key, scaler_type="standard")
        ds_disp = bundle.metadata["display_name"]
        in_ch = len(bundle.channel_names)
        num_cls = bundle.num_classes
        win_sz = bundle.window_size
        mag_idx = bundle.metadata.get("mag_indices", [])
        acc_tri = bundle.metadata.get("acc_triads", [])
        gyro_tri = bundle.metadata.get("gyro_triads", [])
        raw_pool = _unscale_pool(bundle.test.X, bundle.scaler)
        bs = 256 if len(bundle.train.y) >= 5000 else 128

        print("\n" + "=" * 92)
        print(f"STAGE 2 ABLATION: {ds_disp} (T={win_sz}, C={in_ch}, K={num_cls}, train={len(bundle.train.y)}, test={len(bundle.test.y)})")
        print("=" * 92)

        for v_name in variants:
            set_seed(42, num_threads=4)
            if v_name.startswith("(a)"):
                model = HybridCNNCfC(in_ch, num_cls, cfc_units=48, cfc_out=24, dropout=0.2, seed=42)
                trained, tr_info = train_torch_model(
                    model, bundle.train, bundle.val, num_classes=num_cls,
                    weight_strategy="effective_number", epochs=20, batch_size=bs, lr=2e-3, patience=6, seed=42
                )
            elif v_name.startswith("(b)"):
                model = PhysGuardCfC(
                    in_ch, num_cls, window_size=win_sz, mag_indices=mag_idx, acc_triads=acc_tri, gyro_triads=gyro_tri,
                    use_physics_decomp=False, use_channel_decoupled=True, use_reliability_gate=False, seed=42
                )
                trained, tr_info = train_physguard_model(
                    model, bundle.train, bundle.val, num_classes=num_cls, mag_indices=mag_idx,
                    use_perturbation_consistency=False, epochs=20, batch_size=bs, lr=2.5e-3, patience=6, seed=42
                )
            elif v_name.startswith("(c)"):
                model = PhysGuardCfC(
                    in_ch, num_cls, window_size=win_sz, mag_indices=mag_idx, acc_triads=acc_tri, gyro_triads=gyro_tri,
                    use_physics_decomp=True, use_channel_decoupled=True, use_reliability_gate=True, seed=42
                )
                trained, tr_info = train_physguard_model(
                    model, bundle.train, bundle.val, num_classes=num_cls, mag_indices=mag_idx,
                    use_perturbation_consistency=False, epochs=20, batch_size=bs, lr=2.5e-3, patience=6, seed=42
                )
            else:
                model = PhysGuardCfC(
                    in_ch, num_cls, window_size=win_sz, mag_indices=mag_idx, acc_triads=acc_tri, gyro_triads=gyro_tri,
                    use_physics_decomp=True, use_channel_decoupled=True, use_reliability_gate=True, seed=42
                )
                trained, tr_info = train_physguard_model(
                    model, bundle.train, bundle.val, num_classes=num_cls, mag_indices=mag_idx,
                    use_perturbation_consistency=True, epochs=20, batch_size=bs, lr=3e-3, patience=6, seed=42
                )

            p_clean = predict_torch(trained, bundle.test.X, batch_size=256)
            m_clean, _, _ = compute_classification_metrics(bundle.test.y, p_clean, bundle.class_names)

            p_gauss = predict_torch(trained, _apply_test_stress(bundle.test.X, bundle, "gaussian_1.0"), batch_size=256)
            m_gauss, _, _ = compute_classification_metrics(bundle.test.y, p_gauss, bundle.class_names)

            if mag_idx:
                p_mag = predict_torch(trained, _apply_test_stress(bundle.test.X, bundle, "mag_bias_120"), batch_size=256)
                m_mag, _, _ = compute_classification_metrics(bundle.test.y, p_mag, bundle.class_names)
                mag_f1 = m_mag["macro_f1"]
            else:
                mag_f1 = np.nan

            p_drop = predict_torch(trained, _apply_test_stress(bundle.test.X, bundle, "imu_drop_1"), batch_size=256)
            m_drop, _, _ = compute_classification_metrics(bundle.test.y, p_drop, bundle.class_names)

            lat = measure_torch_latency(trained, bundle.scaler, raw_pool)
            row = {
                "dataset_key": ds_key,
                "dataset": ds_disp,
                "variant": v_name,
                "val_macro_f1": round(float(tr_info["best_val_macro_f1"]), 6),
                "clean_macro_f1": round(m_clean["macro_f1"], 6),
                "clean_bal_acc": round(m_clean["balanced_accuracy"], 6),
                "clean_min_recall": round(m_clean["min_class_recall"], 6),
                "gauss_sigma1_f1": round(m_gauss["macro_f1"], 6),
                "mag_bias120_f1": round(float(mag_f1), 6) if np.isfinite(mag_f1) else np.nan,
                "imu_drop1_f1": round(m_drop["macro_f1"], 6),
                "params": count_torch_params(trained),
                "fp32_size_kb": round(torch_model_size_kb(trained), 2),
                "e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
            }
            rows.append(row)
            print(
                f"  [ABL] {v_name:46s} | clean={m_clean['macro_f1']:.4f} | gauss1.0={m_gauss['macro_f1']:.4f} "
                f"| mag120={row['mag_bias120_f1']} | drop1={m_drop['macro_f1']:.4f} | {row['fp32_size_kb']:.1f}KB"
            )
            del trained, model
            gc.collect()

        pd.DataFrame(rows).to_csv(OUT_ABLATION_CSV, index=False)
        del bundle
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_ABLATION_CSV, index=False)
    print(f"\nSaved {OUT_ABLATION_CSV} ({len(df)} rows)")


if __name__ == "__main__":
    main()
