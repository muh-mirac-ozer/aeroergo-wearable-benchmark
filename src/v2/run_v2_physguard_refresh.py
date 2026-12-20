"""Targeted refresh of ONLY PhysGuard-CfC rows across Ablation, Stage 3 Part A & Part B CV."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, wilcoxon

from src.features.tabular import extract_window_features
from src.models import BaselineLSTM, DeepConvLSTM, HybridCNNCfC, TinyHAR
from src.training.metrics import (
    compute_classification_metrics,
    count_torch_params,
    measure_torch_latency,
    torch_model_size_kb,
)
from src.training.trainer import predict_torch, set_seed
from src.v2.datasets_industrial import V2_ALL_KEYS, get_v2_cv_folds, load_v2_dataset
from src.v2.models.modern_sota import (
    AttendAndDiscriminate,
    HARTLite,
    ModernTCNLite,
    ResNet1DSE,
)
from src.v2.models.physguard_cfc import PhysGuardCfC
from src.v2.run_v2_ablation import _apply_test_stress as _apply_abl_stress
from src.v2.run_v2_benchmark_and_stress import (
    CLASSICAL_MODELS,
    CV_MODELS,
    NEURAL_MODELS,
    _apply_stress_scaled,
    _compute_ergo_metrics,
    _exact_mcnemar,
    _train_and_eval_neural,
    _unscale_pool,
)
from src.v2.training_v2 import train_physguard_model

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"
MODELS_V2_DIR = WORKSPACE_ROOT / "models_v2"

TORCH_REGISTRY = {
    "TinyHAR": TinyHAR,
    "ModernTCNLite": ModernTCNLite,
    "HARTLite": HARTLite,
    "AttendAndDiscriminate": AttendAndDiscriminate,
    "ResNet1DSE": ResNet1DSE,
    "DeepConvLSTM": DeepConvLSTM,
    "BiLSTM": BaselineLSTM,
    "HybridCNNCfC": HybridCNNCfC,
    "PhysGuard-CfC": PhysGuardCfC,
}


def refresh_ablation() -> None:
    abl_path = RESULTS_V2_DIR / "v2_ablation.csv"
    old_df = pd.read_csv(abl_path) if abl_path.is_file() else pd.DataFrame()
    datasets = ["lara", "skoda", "opportunity", "pamap2", "mhealth"]
    variants = [
        "(b) + Channel-Decoupled Multi-Scale",
        "(c) + Reliability Gate & AC-Mag",
        "(d) + Perturbation Consistency (Full PhysGuard-CfC)",
    ]
    keep_rows = (
        old_df[old_df["variant"].astype(str).str.startswith("(a)")].to_dict(orient="records")
        if len(old_df)
        else []
    )
    new_rows: List[Dict[str, Any]] = []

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

        print(f"\n=== REFRESH ABLATION: {ds_disp} (T={win_sz}, C={in_ch}, K={num_cls}) ===", flush=True)
        for v_name in variants:
            set_seed(42, num_threads=4)
            if v_name.startswith("(b)"):
                model = PhysGuardCfC(
                    in_ch, num_cls, window_size=win_sz, mag_indices=mag_idx, acc_triads=acc_tri, gyro_triads=gyro_tri,
                    use_physics_decomp=False, use_channel_decoupled=True, use_reliability_gate=False, seed=42,
                )
                trained, tr_info = train_physguard_model(
                    model, bundle.train, bundle.val, num_classes=num_cls, mag_indices=mag_idx,
                    use_perturbation_consistency=False, epochs=24, batch_size=bs, lr=2.5e-3, patience=7, seed=42,
                )
            elif v_name.startswith("(c)"):
                model = PhysGuardCfC(
                    in_ch, num_cls, window_size=win_sz, mag_indices=mag_idx, acc_triads=acc_tri, gyro_triads=gyro_tri,
                    use_physics_decomp=True, use_channel_decoupled=True, use_reliability_gate=True, seed=42,
                )
                trained, tr_info = train_physguard_model(
                    model, bundle.train, bundle.val, num_classes=num_cls, mag_indices=mag_idx,
                    use_perturbation_consistency=False, epochs=24, batch_size=bs, lr=2.5e-3, patience=7, seed=42,
                )
            else:
                # Reuse Part A saved Full PhysGuard-CfC checkpoint for exact 1:1 consistency
                pt_path = MODELS_V2_DIR / ds_key / "PhysGuard-CfC.pt"
                if pt_path.is_file():
                    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
                    model = PhysGuardCfC(**ckpt["model_kwargs"])
                    model.load_state_dict(ckpt["state_dict"])
                    model.eval()
                    trained = model
                    tr_info = {"best_val_macro_f1": float(ckpt["val_macro_f1"])}
                else:
                    model = PhysGuardCfC(
                        in_ch, num_cls, window_size=win_sz, mag_indices=mag_idx, acc_triads=acc_tri, gyro_triads=gyro_tri,
                        use_physics_decomp=True, use_channel_decoupled=True, use_reliability_gate=True, seed=42,
                    )
                    trained, tr_info = train_physguard_model(
                        model, bundle.train, bundle.val, num_classes=num_cls, mag_indices=mag_idx,
                        use_perturbation_consistency=True, epochs=24, batch_size=bs, lr=2.5e-3, patience=7, seed=42,
                    )

            p_clean = predict_torch(trained, bundle.test.X, batch_size=256)
            m_clean, _, _ = compute_classification_metrics(bundle.test.y, p_clean, bundle.class_names)
            p_gauss = predict_torch(trained, _apply_abl_stress(bundle.test.X, bundle, "gaussian_1.0"), batch_size=256)
            m_gauss, _, _ = compute_classification_metrics(bundle.test.y, p_gauss, bundle.class_names)
            if mag_idx:
                p_mag = predict_torch(trained, _apply_abl_stress(bundle.test.X, bundle, "mag_bias_120"), batch_size=256)
                m_mag, _, _ = compute_classification_metrics(bundle.test.y, p_mag, bundle.class_names)
                mag_f1 = m_mag["macro_f1"]
            else:
                mag_f1 = np.nan
            p_drop = predict_torch(trained, _apply_abl_stress(bundle.test.X, bundle, "imu_drop_1"), batch_size=256)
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
            new_rows.append(row)
            print(
                f"  [ABL] {v_name:46s} | clean={m_clean['macro_f1']:.4f} minR={m_clean['min_class_recall']:.4f} "
                f"| gauss1={m_gauss['macro_f1']:.4f} | drop1={m_drop['macro_f1']:.4f} | {row['fp32_size_kb']:.1f}KB",
                flush=True,
            )
            del trained, model
            gc.collect()

        merged = pd.DataFrame(keep_rows + new_rows)
        ds_order = {k: i for i, k in enumerate(datasets)}
        merged["_ds_ord"] = merged["dataset_key"].map(ds_order)
        merged["_v_ord"] = merged["variant"].astype(str).str[:3]
        merged = merged.sort_values(["_ds_ord", "_v_ord"]).drop(columns=["_ds_ord", "_v_ord"])
        merged.to_csv(abl_path, index=False)
        del bundle
        gc.collect()


def _predict_saved_competitor(ds_dir: Path, m_name: str, bundle) -> np.ndarray:
    jb = ds_dir / f"classical_{m_name}.joblib"
    if jb.is_file():
        obj = joblib.load(jb)
        clf = obj["model"]
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
        F_te = obj["feat_scaler"].transform(extract_window_features(bundle.test.X))
        return clf.predict(F_te)
    pt = ds_dir / f"{m_name}.pt"
    ckpt = torch.load(pt, map_location="cpu", weights_only=False)
    mdl = TORCH_REGISTRY[str(ckpt["model_key"])](**ckpt["model_kwargs"])
    mdl.load_state_dict(ckpt["state_dict"])
    mdl.eval()
    return predict_torch(mdl, bundle.test.X, batch_size=256)


def refresh_part_a() -> None:
    main_df = pd.read_csv(RESULTS_V2_DIR / "v2_main_benchmark.csv")
    stress_df = pd.read_csv(RESULTS_V2_DIR / "v2_stress_test.csv")
    ergo_df = pd.read_csv(RESULTS_V2_DIR / "v2_industrial_ergonomics.csv")
    stats_df = pd.read_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv")

    main_keep = main_df[main_df["model"] != "PhysGuard-CfC"].to_dict(orient="records")
    stress_keep = stress_df[stress_df["model"] != "PhysGuard-CfC"].to_dict(orient="records")
    ergo_keep = ergo_df[ergo_df["model"] != "PhysGuard-CfC"].to_dict(orient="records")
    stats_other = stats_df[stats_df["test_type"] != "Exact_McNemar_Clean"].to_dict(orient="records")

    new_main, new_stress, new_gate, new_ergo, new_mcnemar = [], [], [], [], []

    part_a_keys = ["skoda", "mhealth", "lara", "opportunity", "pamap2", "uci_har", "uci_hapt"]
    for ds_key in part_a_keys:
        bundle = load_v2_dataset(ds_key, scaler_type="standard")
        ds_disp = bundle.metadata["display_name"]
        reba_map = bundle.metadata["reba_map"]
        dt_min = float(bundle.step_size / float(bundle.sampling_hz) / 60.0)
        raw_pool = _unscale_pool(bundle.test.X, bundle.scaler)
        ds_dir = MODELS_V2_DIR / ds_key

        print(f"\n=== REFRESH PART A: {ds_disp} ===", flush=True)
        mdl, pg_pred, info, lat = _train_and_eval_neural(
            bundle, "PhysGuard-CfC", seed=42, epochs=26, patience=8,
            save_path=ds_dir / "PhysGuard-CfC.pt", raw_pool=raw_pool,
        )
        assert lat["latency_pred_p50_ms"] <= lat["latency_e2e_p50_ms"]
        new_main.append({
            "dataset_key": ds_key,
            "dataset": ds_disp,
            "model": "PhysGuard-CfC",
            "family": "Proposed",
            "val_macro_f1": round(info["val_macro_f1"], 6),
            "accuracy": round(info["accuracy"], 6),
            "balanced_accuracy": round(info["balanced_accuracy"], 6),
            "macro_f1": round(info["macro_f1"], 6),
            "min_class_recall": round(info["min_class_recall"], 6),
            "num_params": count_torch_params(mdl),
            "fp32_size_kb": round(torch_model_size_kb(mdl), 2),
            "e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
            "pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
            "train_time_sec": round(info["train_time_sec"], 2),
        })
        if ds_key in ("lara", "skoda", "pamap2", "mhealth", "opportunity"):
            new_ergo.append({
                "dataset_key": ds_key,
                "dataset": ds_disp,
                "model": "PhysGuard-CfC",
                **_compute_ergo_metrics(bundle.test.y, pg_pred, reba_map, dt_min),
            })
        print(
            f"  [DL] PhysGuard-CfC | val={info['val_macro_f1']:.4f} | test_F1={info['macro_f1']:.4f} "
            f"| minRec={info['min_class_recall']:.4f} | {torch_model_size_kb(mdl):.1f}KB",
            flush=True,
        )

        # Recompute Exact McNemar vs all 11 saved competitors
        for comp_name in CLASSICAL_MODELS + [m for m in NEURAL_MODELS if m != "PhysGuard-CfC"]:
            y_comp = _predict_saved_competitor(ds_dir, comp_name, bundle)
            n01, n10, p_mc = _exact_mcnemar(bundle.test.y, pg_pred, y_comp)
            new_mcnemar.append({
                "test_type": "Exact_McNemar_Clean",
                "dataset": ds_disp,
                "comparison": f"PhysGuard-CfC vs {comp_name}",
                "n_samples_or_folds": len(bundle.test.y),
                "stat_val": f"n10={n10}/n01={n01}",
                "p_value": p_mc,
                "significant_005": bool(p_mc < 0.05),
            })

        # Field Stress + Gate Diagnostics
        scenarios: List[Any] = [
            ("gaussian_noise", [0.0, 0.25, 0.50, 1.00]),
            ("dropout_zero", [0.50]),
            ("dropout_zoh", [0.50]),
        ]
        if bundle.metadata.get("mag_indices"):
            scenarios.append(("mag_bias", [0.0, 30.0, 60.0, 120.0]))
        if bundle.metadata.get("imu_groups"):
            scenarios.append(("imu_drop_1", [1.0]))

        mdl.eval()
        for scen, levels in scenarios:
            for lvl in levels:
                X_pert, corr_cols = _apply_stress_scaled(bundle.test.X, bundle, scen, lvl, seed=42)
                logits_l, alphas_l = [], []
                with torch.inference_mode():
                    for s in range(0, len(X_pert), 256):
                        lg, ax = mdl.forward_with_aux(torch.from_numpy(X_pert[s : s + 256]))
                        logits_l.append(lg.cpu().numpy())
                        alphas_l.append(ax["alpha"].cpu().numpy())
                p_stress = np.argmax(np.concatenate(logits_l, axis=0), axis=1)
                alpha_mat = np.concatenate(alphas_l, axis=0)[:, : len(bundle.channel_names)]
                clean_cols = [c for c in range(len(bundle.channel_names)) if c not in corr_cols]
                new_gate.append({
                    "dataset": ds_disp,
                    "scenario": scen,
                    "level": lvl,
                    "mean_alpha_all": round(float(np.mean(alpha_mat)), 4),
                    "mean_alpha_clean_ch": round(float(np.mean(alpha_mat[:, clean_cols])), 4) if clean_cols else np.nan,
                    "mean_alpha_corrupted_ch": round(float(np.mean(alpha_mat[:, corr_cols])), 4) if corr_cols else np.nan,
                })
                ms, _, _ = compute_classification_metrics(bundle.test.y, p_stress, bundle.class_names)
                ergo_s = _compute_ergo_metrics(bundle.test.y, p_stress, reba_map, dt_min)
                new_stress.append({
                    "dataset_key": ds_key,
                    "dataset": ds_disp,
                    "scenario": scen,
                    "level": lvl,
                    "model": "PhysGuard-CfC",
                    "macro_f1": round(ms["macro_f1"], 6),
                    "balanced_accuracy": round(ms["balanced_accuracy"], 6),
                    "min_class_recall": round(ms["min_class_recall"], 6),
                    "high_risk_recall": ergo_s["high_risk_recall"],
                    "high_risk_fnr": ergo_s["high_risk_fnr"],
                })

        del mdl, bundle
        gc.collect()

    pd.DataFrame(main_keep + new_main).to_csv(RESULTS_V2_DIR / "v2_main_benchmark.csv", index=False)
    pd.DataFrame(stress_keep + new_stress).to_csv(RESULTS_V2_DIR / "v2_stress_test.csv", index=False)
    pd.DataFrame(new_gate).to_csv(RESULTS_V2_DIR / "v2_gate_diagnostics.csv", index=False)
    pd.DataFrame(ergo_keep + new_ergo).to_csv(RESULTS_V2_DIR / "v2_industrial_ergonomics.csv", index=False)
    pd.DataFrame(new_mcnemar + stats_other).to_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv", index=False)
    print("Saved Refreshed Part A CSVs!", flush=True)


def refresh_part_b() -> None:
    cv_df = pd.read_csv(RESULTS_V2_DIR / "v2_groupkfold_cv.csv")
    stats_df = pd.read_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv")
    cv_keep = cv_df[cv_df["model"] != "PhysGuard-CfC"].to_dict(orient="records")
    mcnemar_keep = stats_df[stats_df["test_type"] == "Exact_McNemar_Clean"].to_dict(orient="records")

    new_cv: List[Dict[str, Any]] = []
    cv_datasets = [k for k in ("mhealth", "pamap2", "skoda", "opportunity", "lara") if k in V2_ALL_KEYS]
    for ds_key in cv_datasets:
        print(f"\n=== REFRESH PART B CV: {ds_key.upper()} ===", flush=True)
        for fid, b_fold in enumerate(get_v2_cv_folds(ds_key)):
            ds_disp = b_fold.metadata["display_name"]
            _, _, info, _ = _train_and_eval_neural(b_fold, "PhysGuard-CfC", seed=42, epochs=20, patience=6)
            new_cv.append({
                "dataset_key": ds_key,
                "dataset": ds_disp,
                "fold": fid,
                "model": "PhysGuard-CfC",
                "val_macro_f1": round(info["val_macro_f1"], 6),
                "macro_f1": round(info["macro_f1"], 6),
                "balanced_accuracy": round(info["balanced_accuracy"], 6),
                "min_class_recall": round(info["min_class_recall"], 6),
            })
            print(f"  [{ds_disp} Fold {fid}] PhysGuard-CfC | MacroF1={info['macro_f1']:.4f} | MinRec={info['min_class_recall']:.4f}", flush=True)
            del b_fold
            gc.collect()

    merged_cv = pd.DataFrame(cv_keep + new_cv)
    merged_cv.to_csv(RESULTS_V2_DIR / "v2_groupkfold_cv.csv", index=False)

    # Recompute Friedman & Wilcoxon tests cleanly from merged_cv
    cv_stat_rows: List[Dict[str, Any]] = []
    for ds_key in cv_datasets:
        sub = merged_cv[merged_cv["dataset_key"] == ds_key]
        ds_disp = str(sub["dataset"].iloc[0])
        piv = sub.pivot(index="fold", columns="model", values="macro_f1").sort_index()
        n_folds = len(piv)
        arrays = [piv[m].values for m in CV_MODELS]
        chi2_f, p_fried = friedmanchisquare(*arrays)
        cv_stat_rows.append({
            "test_type": "Friedman_CV",
            "dataset": ds_disp,
            "comparison": f"All {len(CV_MODELS)} models",
            "n_samples_or_folds": n_folds,
            "stat_val": f"chi2={chi2_f:.4f}",
            "p_value": float(p_fried),
            "significant_005": bool(p_fried < 0.05),
        })
        pg_vec = piv["PhysGuard-CfC"].values
        for m_other in CV_MODELS:
            if m_other == "PhysGuard-CfC":
                continue
            ov = piv[m_other].values
            diff = pg_vec - ov
            if np.all(diff == 0):
                w_stat, p_wil = 0.0, 1.0
            else:
                w_stat, p_wil = wilcoxon(pg_vec, ov)
            cv_stat_rows.append({
                "test_type": "Wilcoxon_CV",
                "dataset": ds_disp,
                "comparison": f"PhysGuard-CfC vs {m_other}",
                "n_samples_or_folds": n_folds,
                "stat_val": f"W={w_stat:.2f}, d={np.mean(diff):+.4f}",
                "p_value": float(p_wil),
                "significant_005": bool(p_wil < 0.05),
            })

    pd.DataFrame(mcnemar_keep + cv_stat_rows).to_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv", index=False)
    print("Saved Refreshed Part B CV & Statistical Tests!", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Targeted PhysGuard-CfC V2 Refresh")
    parser.add_argument("--stage", choices=["all", "ablation", "part_a", "part_b"], default="all")
    args = parser.parse_args()
    if args.stage in ("all", "ablation"):
        refresh_ablation()
    if args.stage in ("all", "part_a"):
        refresh_part_a()
    if args.stage in ("all", "part_b"):
        refresh_part_b()
