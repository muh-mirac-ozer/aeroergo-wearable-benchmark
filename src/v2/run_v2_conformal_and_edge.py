"""Stage 4 & 5 Runner: Val-Only Temperature Scaling, Split-Conformal (APS/RAPS), CRC, OOD Fault Detection & INT8 Edge Profiling."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from src.models import BaselineLSTM, DeepConvLSTM, HybridCNNCfC, TinyHAR
from src.v2.conformal_risk import (
    brier_np,
    ece_mce_np,
    evaluate_conformal_risk_control,
    evaluate_ood_fault_detection,
    evaluate_split_conformal,
    fit_temperature_val_only,
    nll_np,
    softmax_np,
)
from src.v2.datasets_industrial import V2_ALL_KEYS, load_v2_dataset
from src.v2.edge_quantization import profile_model_edge_int8
from src.v2.models.modern_sota import AttendAndDiscriminate, HARTLite, ModernTCNLite, ResNet1DSE
from src.v2.models.physguard_cfc import PhysGuardCfC
from src.features.tabular import extract_window_features

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MODELS_V2_DIR = WORKSPACE_ROOT / "models_v2"
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"

TORCH_REGISTRY = {
    "PhysGuard-CfC": PhysGuardCfC,
    "TinyHAR": TinyHAR,
    "ModernTCNLite": ModernTCNLite,
    "HARTLite": HARTLite,
    "AttendAndDiscriminate": AttendAndDiscriminate,
    "ResNet1DSE": ResNet1DSE,
    "DeepConvLSTM": DeepConvLSTM,
    "BiLSTM": BaselineLSTM,
    "HybridCNNCfC": HybridCNNCfC,
}


def _load_torch_ckpt(ckpt_path: Path) -> Tuple[torch.nn.Module, str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cls_name = str(ckpt["model_class"])
    if cls_name == "BaselineLSTM":
        cls_name = "BiLSTM"
    model = TORCH_REGISTRY[str(ckpt["model_key"])](**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, str(ckpt["scaler_type"])


@torch.inference_mode()
def _torch_logits(model: torch.nn.Module, X_scaled: np.ndarray) -> np.ndarray:
    outs = []
    for s in range(0, len(X_scaled), 256):
        xb = torch.from_numpy(np.ascontiguousarray(X_scaled[s : s + 256], dtype=np.float32))
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _classical_logits(joblib_path: Path, X_scaled: np.ndarray) -> np.ndarray:
    obj = joblib.load(joblib_path)
    clf = obj["model"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    feat_sc = obj["feat_scaler"]
    F = feat_sc.transform(extract_window_features(X_scaled))
    if hasattr(clf, "predict_proba"):
        probs = np.asarray(clf.predict_proba(F), dtype=np.float64)
        return np.log(np.clip(probs, 1e-6, 1.0))
    return np.asarray(clf.decision_function(F), dtype=np.float64)


def _split_val_for_ts_and_conformal(y_val: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified 40% temperature-fitting / 60% split-conformal calibration strictly within S_va."""
    try:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=seed)
        ts_idx, cal_idx = next(sss.split(np.zeros(len(y_val)), y_val))
        return ts_idx, cal_idx
    except ValueError:
        n_ts = max(1, int(0.4 * len(y_val)))
        idx = np.arange(len(y_val))
        return idx[:n_ts], idx[n_ts:]


def _make_fault_batches(bundle) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    X_clean = bundle.test.X
    faults: Dict[str, np.ndarray] = {
        "Gaussian Noise (sigma=0.50)": X_clean + rng.normal(0.0, 0.50, size=X_clean.shape).astype(np.float32),
        "Gaussian Noise (sigma=1.00)": X_clean + rng.normal(0.0, 1.00, size=X_clean.shape).astype(np.float32),
    }
    mag_idx = bundle.metadata.get("mag_indices", [])
    if mag_idx:
        for b_raw in (30.0, 120.0):
            X_b = X_clean.copy()
            # Apply raw bias scaled consistently into normalized units
            bias_scaled = (b_raw / bundle.scaler.scale_[mag_idx]).astype(np.float32)
            X_b[:, :, mag_idx] += bias_scaled[None, None, :]
            faults[f"Ferromagnetic Bias (DeltaB={int(b_raw)})"] = X_b
    imu_groups = bundle.metadata.get("imu_groups", {})
    if imu_groups:
        first_node = next(iter(imu_groups.keys()))
        cols = imu_groups[first_node]
        X_drop = X_clean.copy()
        X_drop[:, :, cols] = 0.0
        faults[f"1-IMU Failure ({first_node})"] = X_drop
    return faults


def main() -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    cp_rows: List[Dict[str, Any]] = []
    crc_rows: List[Dict[str, Any]] = []
    ood_rows: List[Dict[str, Any]] = []
    edge_rows: List[Dict[str, Any]] = []

    conformal_models = ["PhysGuard-CfC", "TinyHAR", "ModernTCNLite", "HARTLite", "RandomForest", "ExtraTrees"]
    edge_models = ["PhysGuard-CfC", "TinyHAR", "ModernTCNLite", "HARTLite", "AttendAndDiscriminate", "ResNet1DSE", "DeepConvLSTM", "BiLSTM", "HybridCNNCfC"]

    for ds_key in V2_ALL_KEYS:
        ds_dir = MODELS_V2_DIR / ds_key
        if not ds_dir.is_dir():
            print(f"[SKIP] Missing {ds_dir}")
            continue
        bundle = load_v2_dataset(ds_key, scaler_type="standard")
        ds_disp = bundle.metadata["display_name"]
        risk_map = bundle.metadata["reba_map"]
        ts_idx, cal_idx = _split_val_for_ts_and_conformal(bundle.val.y, seed=42)
        y_ts, y_cal, y_te = bundle.val.y[ts_idx], bundle.val.y[cal_idx], bundle.test.y

        print("\n" + "=" * 90)
        print(f"STAGE 4 & 5: {ds_disp} (n_val_ts={len(ts_idx)}, n_val_cal={len(cal_idx)}, n_test={len(y_te)})")
        print("=" * 90)

        # Pick available classical winner checkpoint
        cls_ckpts = sorted(ds_dir.glob("classical_*.joblib"))
        for m_name in conformal_models:
            pt_path = ds_dir / f"{m_name}.pt"
            jb_path = ds_dir / f"classical_{m_name}.joblib"
            if pt_path.is_file():
                mdl, _ = _load_torch_ckpt(pt_path)
                z_val = _torch_logits(mdl, bundle.val.X)
                z_te = _torch_logits(mdl, bundle.test.X)
                if m_name == "PhysGuard-CfC":
                    faults = _make_fault_batches(bundle)
                    for r_ood in evaluate_ood_fault_detection(mdl, bundle.test.X, faults, X_cal=bundle.val.X):
                        ood_rows.append({"dataset_key": ds_key, "dataset": ds_disp, **r_ood})
                del mdl
            elif jb_path.is_file():
                z_val = _classical_logits(jb_path, bundle.val.X)
                z_te = _classical_logits(jb_path, bundle.test.X)
            else:
                continue

            T_opt = fit_temperature_val_only(z_val[ts_idx], y_ts)
            p_cal = softmax_np(z_val[cal_idx], temp=T_opt)
            p_raw = softmax_np(z_te, temp=1.0)
            p_te = softmax_np(z_te, temp=T_opt)
            ece_r, mce_r = ece_mce_np(p_raw, y_te)
            ece_c, mce_c = ece_mce_np(p_te, y_te)
            bri_r = brier_np(p_raw, y_te, bundle.num_classes)
            bri_c = brier_np(p_te, y_te, bundle.num_classes)
            print(f"  [Conformal] {m_name:16s} | T_val={T_opt:.3f} | ECE {ece_r:.4f}->{ece_c:.4f}")

            for r_cp in evaluate_split_conformal(p_cal, y_cal, p_te, y_te, alphas=(0.05, 0.10, 0.15)):
                cp_rows.append({
                    "dataset_key": ds_key,
                    "dataset": ds_disp,
                    "model": m_name,
                    "temp_val": round(T_opt, 4),
                    "ece_raw": round(ece_r, 6),
                    "ece_cal": round(ece_c, 6),
                    "brier_raw": round(bri_r, 6),
                    "brier_cal": round(bri_c, 6),
                    **r_cp,
                })

            for r_crc in evaluate_conformal_risk_control(p_cal, y_cal, p_te, y_te, risk_map, alpha_risks=(0.01, 0.02, 0.05)):
                crc_rows.append({
                    "dataset_key": ds_key,
                    "dataset": ds_disp,
                    "model": m_name,
                    **r_crc,
                })

        # Stage 5: Edge INT8 Quantization & Cortex-M4/M7 profiling
        for m_name in edge_models:
            pt_path = ds_dir / f"{m_name}.pt"
            if not pt_path.is_file():
                continue
            mdl, _ = _load_torch_ckpt(pt_path)
            erow = profile_model_edge_int8(mdl, ds_disp, m_name, bundle.test.X, bundle.test.y, bundle.num_classes)
            erow["dataset_key"] = ds_key
            edge_rows.append(erow)
            print(
                f"  [Edge INT8] {m_name:22s} | params={erow['params']:6d} | MACs={erow['macs']:9,d} | "
                f"FP32={erow['fp32_size_kb']:6.1f}KB -> MCU_INT8={erow['mcu_flash_int8_kb']:5.1f}KB | "
                f"dF1={erow['delta_f1_int8']:+.4f} | M4={erow['fits_cortex_m4_256k']}"
            )
            del mdl

        del bundle
        gc.collect()

    pd.DataFrame(cp_rows).to_csv(RESULTS_V2_DIR / "v2_conformal_prediction.csv", index=False)
    pd.DataFrame(crc_rows).to_csv(RESULTS_V2_DIR / "v2_conformal_risk_control.csv", index=False)
    pd.DataFrame(ood_rows).to_csv(RESULTS_V2_DIR / "v2_ood_fault_detection.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(RESULTS_V2_DIR / "v2_edge_quantization.csv", index=False)
    print("\nSaved Stage 4 & 5 CSVs cleanly in results_v2/!")


if __name__ == "__main__":
    main()
