"""Stage 3 Runner: 12-Model SOTA Benchmark, Multi-Fold Subject/Block GroupKFold CV, Stress Tests & Industrial REBA."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, friedmanchisquare, wilcoxon
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from src.data.base import ChannelScaler, DatasetBundle
from src.data.weights import compute_class_weights, to_sklearn_class_weight
from src.features.tabular import extract_window_features
from src.models import (
    BaselineLSTM,
    DeepConvLSTM,
    HybridCNNCfC,
    TinyHAR,
    build_classical_model,
    classical_model_size_kb,
    count_classical_params,
)
from src.training.metrics import (
    compute_classification_metrics,
    count_torch_params,
    measure_classical_latency,
    measure_torch_latency,
    torch_model_size_kb,
)
from src.training.trainer import predict_torch, set_seed, train_torch_model
from src.v2.datasets_industrial import V2_ALL_KEYS, get_v2_cv_folds, load_v2_dataset
from src.v2.models.modern_sota import (
    AttendAndDiscriminate,
    HARTLite,
    ModernTCNLite,
    ResNet1DSE,
)
from src.v2.models.physguard_cfc import PhysGuardCfC
from src.v2.training_v2 import train_physguard_model

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MODELS_V2_DIR = WORKSPACE_ROOT / "models_v2"
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"

CLASSICAL_MODELS: List[str] = ["ExtraTrees", "RandomForest", "LinearSVC"]
NEURAL_MODELS: List[str] = [
    "DeepConvLSTM",
    "BiLSTM",
    "TinyHAR",
    "HybridCNNCfC",
    "AttendAndDiscriminate",
    "ModernTCNLite",
    "HARTLite",
    "ResNet1DSE",
    "PhysGuard-CfC",
]
CV_MODELS: List[str] = [
    "RandomForest",
    "ExtraTrees",
    "TinyHAR",
    "AttendAndDiscriminate",
    "ModernTCNLite",
    "HARTLite",
    "PhysGuard-CfC",
]


def _unscale_pool(X_scaled: np.ndarray, scaler, max_n: int = 300) -> np.ndarray:
    sub = X_scaled[:max_n]
    return np.ascontiguousarray(sub * scaler.scale_ + scaler.center_, dtype=np.float32)


def _build_neural_model(name: str, bundle: DatasetBundle, seed: int = 42) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    in_ch = len(bundle.channel_names)
    num_cls = bundle.num_classes
    win_sz = bundle.window_size
    if name == "DeepConvLSTM":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "conv_channels": 32, "lstm_hidden": 48, "dropout": 0.25}
        return DeepConvLSTM(**kw), kw
    if name == "BiLSTM":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "hidden_size": 64, "num_layers": 2, "dropout": 0.25, "bidirectional": True}
        return BaselineLSTM(**kw), kw
    if name == "TinyHAR":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "filter_num": 16, "dropout": 0.2}
        return TinyHAR(**kw), kw
    if name == "HybridCNNCfC":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "cfc_units": 48, "cfc_out": 24, "dropout": 0.2, "seed": seed}
        return HybridCNNCfC(**kw), kw
    if name == "AttendAndDiscriminate":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "conv_dim": 32, "gru_dim": 48, "dropout": 0.2}
        return AttendAndDiscriminate(**kw), kw
    if name == "ModernTCNLite":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "d_model": 48, "patch_size": 4, "dropout": 0.15}
        return ModernTCNLite(**kw), kw
    if name == "HARTLite":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "d_model": 48, "num_heads": 4, "patch_size": 4, "dropout": 0.15}
        return HARTLite(**kw), kw
    if name == "ResNet1DSE":
        kw = {"in_channels": in_ch, "num_classes": num_cls, "base_ch": 32, "dropout": 0.2}
        return ResNet1DSE(**kw), kw
    if name == "PhysGuard-CfC":
        kw = {
            "in_channels": in_ch,
            "num_classes": num_cls,
            "window_size": win_sz,
            "mag_indices": list(bundle.metadata.get("mag_indices", [])),
            "acc_triads": [list(t) for t in bundle.metadata.get("acc_triads", [])],
            "gyro_triads": [list(t) for t in bundle.metadata.get("gyro_triads", [])],
            "filter_num": 12,
            "fuse_dim": 40,
            "spatial_dim": 12,
            "cfc_units": 44,
            "cfc_out": 26,
            "dropout": 0.12,
            "seed": seed,
        }
        return PhysGuardCfC(**kw), kw
    raise ValueError(f"Unknown model {name}")


def _train_and_eval_classical(
    bundle: DatasetBundle,
    model_name: str,
    seed: int = 42,
    save_path: Path | None = None,
    raw_pool: np.ndarray | None = None,
) -> Tuple[Any, ChannelScaler, np.ndarray, Dict[str, Any], float, Dict[str, float]]:
    F_tr = extract_window_features(bundle.train.X)
    F_va = extract_window_features(bundle.val.X)
    F_te = extract_window_features(bundle.test.X)
    fs = ChannelScaler("standard").fit(F_tr)
    F_tr = fs.transform(F_tr, inplace=True)
    F_va = fs.transform(F_va, inplace=True)
    F_te = fs.transform(F_te, inplace=True)

    cw = to_sklearn_class_weight(
        compute_class_weights(bundle.train.y, bundle.num_classes, strategy="effective_number", beta=0.999)
    )
    clf = build_classical_model(model_name, class_weight_dict=cw, seed=seed)
    t0 = time.perf_counter()
    clf.fit(F_tr, bundle.train.y)
    tr_sec = float(time.perf_counter() - t0)

    va_sum, _, _ = compute_classification_metrics(bundle.val.y, clf.predict(F_va), bundle.class_names)
    te_pred = clf.predict(F_te)
    te_sum, _, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)

    lat = {"latency_e2e_p50_ms": 0.0, "latency_e2e_p95_ms": 0.0, "latency_pred_p50_ms": 0.0, "latency_pred_p95_ms": 0.0}
    if raw_pool is not None:
        lat = measure_classical_latency(clf, bundle.scaler, fs, raw_pool, use_extractor=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": model_name,
                "model": clf,
                "signal_scaler": bundle.scaler,
                "feat_scaler": fs,
                "channel_names": bundle.channel_names,
                "class_names": bundle.class_names,
            },
            save_path,
        )
    return clf, fs, te_pred, {**te_sum, "val_macro_f1": va_sum["macro_f1"], "train_time_sec": tr_sec}, tr_sec, lat


def _train_and_eval_neural(
    bundle: DatasetBundle,
    model_name: str,
    seed: int = 42,
    epochs: int = 28,
    patience: int = 7,
    save_path: Path | None = None,
    raw_pool: np.ndarray | None = None,
) -> Tuple[torch.nn.Module, np.ndarray, Dict[str, Any], Dict[str, float]]:
    set_seed(seed=seed, num_threads=4)
    model, kwargs = _build_neural_model(model_name, bundle, seed=seed)
    bs = 256 if len(bundle.train.y) >= 5000 else 128

    if model_name == "PhysGuard-CfC":
        trained, tr_info = train_physguard_model(
            model,
            bundle.train,
            bundle.val,
            num_classes=bundle.num_classes,
            mag_indices=bundle.metadata.get("mag_indices", []),
            use_perturbation_consistency=True,
            epochs=epochs,
            batch_size=bs,
            lr=2.5e-3,
            patience=patience,
            seed=seed,
        )
    else:
        trained, tr_info = train_torch_model(
            model,
            bundle.train,
            bundle.val,
            num_classes=bundle.num_classes,
            weight_strategy="effective_number",
            epochs=epochs,
            batch_size=bs,
            lr=2e-3,
            patience=patience,
            seed=seed,
        )

    te_pred = predict_torch(trained, bundle.test.X, batch_size=256)
    te_sum, _, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)
    lat = {"latency_e2e_p50_ms": 0.0, "latency_e2e_p95_ms": 0.0, "latency_pred_p50_ms": 0.0, "latency_pred_p95_ms": 0.0}
    if raw_pool is not None:
        lat = measure_torch_latency(trained, bundle.scaler, raw_pool)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_key": model_name,
                "model_class": type(trained).__name__,
                "model_kwargs": kwargs,
                "state_dict": trained.state_dict(),
                "scaler_type": bundle.scaler_type,
                "scaler_center": bundle.scaler.center_,
                "scaler_scale": bundle.scaler.scale_,
                "channel_names": bundle.channel_names,
                "class_names": bundle.class_names,
                "val_macro_f1": float(tr_info["best_val_macro_f1"]),
            },
            save_path,
        )
    info = {**te_sum, "val_macro_f1": tr_info["best_val_macro_f1"], "train_time_sec": tr_info["train_time_sec"]}
    return trained, te_pred, info, lat


def _compute_ergo_metrics(y_true: np.ndarray, y_pred: np.ndarray, reba_map: Dict[int, Tuple[int, int]], dt_window_min: float) -> Dict[str, float]:
    true_tiers = np.array([reba_map[int(c)][0] for c in y_true], dtype=np.int64)
    pred_tiers = np.array([reba_map[int(c)][0] for c in y_pred], dtype=np.int64)
    true_scores = np.array([reba_map[int(c)][1] for c in y_true], dtype=np.float64)
    pred_scores = np.array([reba_map[int(c)][1] for c in y_pred], dtype=np.float64)

    tier_acc = float(accuracy_score(true_tiers, pred_tiers))
    tier_f1 = float(f1_score(true_tiers, pred_tiers, labels=[0, 1, 2], average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(true_tiers, pred_tiers, labels=[0, 1, 2], weights="quadratic"))
    hi_mask = true_tiers == 2
    hi_rec = float(np.mean(pred_tiers[hi_mask] == 2)) if hi_mask.any() else 1.0
    hi_fnr = 1.0 - hi_rec
    cum_true = float(np.sum(true_scores) * dt_window_min)
    cum_pred = float(np.sum(pred_scores) * dt_window_min)
    eps_cum = 100.0 * abs(cum_pred - cum_true) / max(cum_true, 1e-6)
    return {
        "reba_tier_accuracy": round(tier_acc, 6),
        "reba_tier_macro_f1": round(tier_f1, 6),
        "reba_qwk": round(qwk, 6),
        "high_risk_recall": round(hi_rec, 6),
        "high_risk_fnr": round(hi_fnr, 6),
        "cum_reba_min_true": round(cum_true, 2),
        "cum_reba_min_pred": round(cum_pred, 2),
        "cum_exposure_error_pct": round(eps_cum, 4),
    }


def _apply_stress_scaled(X_scaled: np.ndarray, bundle: DatasetBundle, scenario: str, level: float, seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Apply physical test perturbations and return (X_perturbed_scaled, corrupted_channel_indices)."""
    rng = np.random.default_rng(seed)
    X_out = np.array(X_scaled, dtype=np.float32, copy=True)
    c_tot = X_out.shape[-1]
    if level == 0.0 and scenario != "imu_drop_1":
        return X_out, []

    if scenario == "gaussian_noise":
        X_out += rng.normal(0.0, float(level), size=X_out.shape).astype(np.float32)
        return X_out, list(range(c_tot))

    if scenario == "dropout_zero":
        mask = rng.random(X_out.shape[:2]) < float(level)
        mask[:, 0] = False
        X_out[mask, :] = 0.0
        return X_out, list(range(c_tot))

    if scenario == "dropout_zoh":
        mask = rng.random(X_out.shape[:2]) < float(level)
        mask[:, 0] = False
        for t in range(1, X_out.shape[1]):
            dropped = mask[:, t]
            if dropped.any():
                X_out[dropped, t, :] = X_out[dropped, t - 1, :]
        return X_out, list(range(c_tot))

    if scenario == "mag_bias":
        mag_idx = list(bundle.metadata.get("mag_indices", []))
        if not mag_idx:
            return X_out, []
        axis_mult = np.array([1.0, -0.7, 0.5], dtype=np.float32)
        for k, col in enumerate(mag_idx):
            raw_shift = np.float32(level) * axis_mult[k % 3]
            X_out[:, :, col] += raw_shift / np.float32(max(bundle.scaler.scale_[col], 1e-6))
        return X_out, mag_idx

    if scenario == "imu_drop_1":
        imu_groups = bundle.metadata.get("imu_groups", {})
        if not imu_groups or level == 0.0:
            return X_out, []
        first_node = next(iter(imu_groups.keys()))
        cols = list(imu_groups[first_node])
        X_out[:, :, cols] = 0.0
        return X_out, cols

    raise ValueError(scenario)


def _exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_ref: np.ndarray) -> Tuple[int, int, float]:
    a_ok = pred_a == y_true
    r_ok = pred_ref == y_true
    n01 = int(np.sum((~a_ok) & r_ok))
    n10 = int(np.sum(a_ok & (~r_ok)))
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


def main(part: str = "all") -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_V2_DIR.mkdir(parents=True, exist_ok=True)

    main_rows: List[Dict[str, Any]] = []
    stress_rows: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    ergo_rows: List[Dict[str, Any]] = []
    stat_rows: List[Dict[str, Any]] = []
    cv_rows: List[Dict[str, Any]] = []

    if part == "b" and (RESULTS_V2_DIR / "v2_statistical_tests.csv").exists():
        existing_stats = pd.read_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv")
        stat_rows = [
            row for row in existing_stats.to_dict(orient="records")
            if str(row.get("test_type", "")).startswith("Exact_McNemar")
        ]

    stress_eval_models = ["ExtraTrees", "RandomForest", "TinyHAR", "HybridCNNCfC", "ModernTCNLite", "HARTLite", "AttendAndDiscriminate", "BiLSTM", "PhysGuard-CfC"]

    # ------------------------------------------------------------------
    # PART A: Locked-Split 12-Model SOTA Benchmark + Stress + REBA + McNemar
    # ------------------------------------------------------------------
    part_a_keys = V2_ALL_KEYS if part in ("all", "a") else ()
    for ds_key in part_a_keys:
        bundle = load_v2_dataset(ds_key, scaler_type="standard")
        ds_disp = bundle.metadata["display_name"]
        reba_map = bundle.metadata["reba_map"]
        dt_min = float(bundle.step_size / float(bundle.sampling_hz) / 60.0)
        raw_pool = _unscale_pool(bundle.test.X, bundle.scaler)
        ds_dir = MODELS_V2_DIR / ds_key
        ds_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 95)
        print(f"STAGE 3 BENCHMARK: {ds_disp} (T={bundle.window_size}, C={len(bundle.channel_names)}, K={bundle.num_classes}, N_tr={len(bundle.train.y)}, N_va={len(bundle.val.y)}, N_te={len(bundle.test.y)})")
        print("=" * 95)

        preds_cache: Dict[str, np.ndarray] = {}
        trained_objs: Dict[str, Any] = {}

        for m_name in CLASSICAL_MODELS:
            clf, fs, y_pred, info, tr_sec, lat = _train_and_eval_classical(
                bundle, m_name, seed=42, save_path=ds_dir / f"classical_{m_name}.joblib", raw_pool=raw_pool
            )
            assert lat["latency_pred_p50_ms"] <= lat["latency_e2e_p50_ms"]
            preds_cache[m_name] = y_pred
            if m_name in stress_eval_models:
                trained_objs[m_name] = ("classical", clf, fs)
            main_rows.append({
                "dataset_key": ds_key,
                "dataset": ds_disp,
                "model": m_name,
                "family": "Classical ML",
                "val_macro_f1": round(info["val_macro_f1"], 6),
                "accuracy": round(info["accuracy"], 6),
                "balanced_accuracy": round(info["balanced_accuracy"], 6),
                "macro_f1": round(info["macro_f1"], 6),
                "min_class_recall": round(info["min_class_recall"], 6),
                "num_params": count_classical_params(clf),
                "fp32_size_kb": round(classical_model_size_kb(clf), 2),
                "e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
                "pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
                "train_time_sec": round(tr_sec, 2),
            })
            if ds_key in ("lara", "skoda", "pamap2", "mhealth", "opportunity"):
                ergo_rows.append({"dataset_key": ds_key, "dataset": ds_disp, "model": m_name, **_compute_ergo_metrics(bundle.test.y, y_pred, reba_map, dt_min)})
            print(f"  [CLS] {m_name:22s} | val={info['val_macro_f1']:.4f} | test_F1={info['macro_f1']:.4f} | minRec={info['min_class_recall']:.4f} | e2e={lat['latency_e2e_p50_ms']:.3f}ms")

        for m_name in NEURAL_MODELS:
            mdl, y_pred, info, lat = _train_and_eval_neural(
                bundle, m_name, seed=42, epochs=20, patience=5, save_path=ds_dir / f"{m_name}.pt", raw_pool=raw_pool
            )
            assert lat["latency_pred_p50_ms"] <= lat["latency_e2e_p50_ms"]
            preds_cache[m_name] = y_pred
            if m_name in stress_eval_models:
                trained_objs[m_name] = ("dl", mdl, None)
            main_rows.append({
                "dataset_key": ds_key,
                "dataset": ds_disp,
                "model": m_name,
                "family": "Proposed" if m_name == "PhysGuard-CfC" else "Deep Learning",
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
                ergo_rows.append({"dataset_key": ds_key, "dataset": ds_disp, "model": m_name, **_compute_ergo_metrics(bundle.test.y, y_pred, reba_map, dt_min)})
            print(f"  [DL ] {m_name:22s} | val={info['val_macro_f1']:.4f} | test_F1={info['macro_f1']:.4f} | minRec={info['min_class_recall']:.4f} | e2e={lat['latency_e2e_p50_ms']:.3f}ms | {torch_model_size_kb(mdl):.1f}KB")

        # Exact McNemar vs PhysGuard-CfC
        pg_pred = preds_cache["PhysGuard-CfC"]
        for m_name, y_p in preds_cache.items():
            if m_name == "PhysGuard-CfC":
                continue
            n01, n10, p_mc = _exact_mcnemar(bundle.test.y, pg_pred, y_p)
            stat_rows.append({
                "test_type": "Exact_McNemar_Clean",
                "dataset": ds_disp,
                "comparison": f"PhysGuard-CfC vs {m_name}",
                "n_samples_or_folds": len(bundle.test.y),
                "stat_val": f"n10={n10}/n01={n01}",
                "p_value": p_mc,
                "significant_005": bool(p_mc < 0.05),
            })

        # Heavy Field Stress Tests (Zero retraining)
        scenarios: List[Tuple[str, List[float]]] = [
            ("gaussian_noise", [0.0, 0.25, 0.50, 1.00]),
            ("dropout_zero", [0.50]),
            ("dropout_zoh", [0.50]),
        ]
        if bundle.metadata.get("mag_indices"):
            scenarios.append(("mag_bias", [0.0, 30.0, 60.0, 120.0]))
        if bundle.metadata.get("imu_groups"):
            scenarios.append(("imu_drop_1", [1.0]))

        for scen, levels in scenarios:
            for lvl in levels:
                X_pert, corr_cols = _apply_stress_scaled(bundle.test.X, bundle, scen, lvl, seed=42)
                for m_name, (fam, obj_m, fs_m) in trained_objs.items():
                    if fam == "dl":
                        if m_name == "PhysGuard-CfC" and hasattr(obj_m, "forward_with_aux"):
                            obj_m.eval()
                            logits_l, alphas_l = [], []
                            with torch.inference_mode():
                                for s in range(0, len(X_pert), 256):
                                    lg, ax = obj_m.forward_with_aux(torch.from_numpy(X_pert[s : s + 256]))
                                    logits_l.append(lg.cpu().numpy())
                                    alphas_l.append(ax["alpha"].cpu().numpy())
                            p_stress = np.argmax(np.concatenate(logits_l, axis=0), axis=1)
                            alpha_mat = np.concatenate(alphas_l, axis=0)[:, : len(bundle.channel_names)]
                            clean_cols = [c for c in range(len(bundle.channel_names)) if c not in corr_cols]
                            gate_rows.append({
                                "dataset": ds_disp,
                                "scenario": scen,
                                "level": lvl,
                                "mean_alpha_all": round(float(np.mean(alpha_mat)), 4),
                                "mean_alpha_clean_ch": round(float(np.mean(alpha_mat[:, clean_cols])), 4) if clean_cols else np.nan,
                                "mean_alpha_corrupted_ch": round(float(np.mean(alpha_mat[:, corr_cols])), 4) if corr_cols else np.nan,
                            })
                        else:
                            p_stress = predict_torch(obj_m, X_pert, batch_size=256)
                    else:
                        F_p = fs_m.transform(extract_window_features(X_pert))
                        p_stress = obj_m.predict(F_p)

                    ms, _, _ = compute_classification_metrics(bundle.test.y, p_stress, bundle.class_names)
                    ergo_s = _compute_ergo_metrics(bundle.test.y, p_stress, reba_map, dt_min)
                    stress_rows.append({
                        "dataset_key": ds_key,
                        "dataset": ds_disp,
                        "scenario": scen,
                        "level": lvl,
                        "model": m_name,
                        "macro_f1": round(ms["macro_f1"], 6),
                        "balanced_accuracy": round(ms["balanced_accuracy"], 6),
                        "min_class_recall": round(ms["min_class_recall"], 6),
                        "high_risk_recall": ergo_s["high_risk_recall"],
                        "high_risk_fnr": ergo_s["high_risk_fnr"],
                    })

        pd.DataFrame(main_rows).to_csv(RESULTS_V2_DIR / "v2_main_benchmark.csv", index=False)
        pd.DataFrame(stress_rows).to_csv(RESULTS_V2_DIR / "v2_stress_test.csv", index=False)
        pd.DataFrame(gate_rows).to_csv(RESULTS_V2_DIR / "v2_gate_diagnostics.csv", index=False)
        pd.DataFrame(ergo_rows).to_csv(RESULTS_V2_DIR / "v2_industrial_ergonomics.csv", index=False)
        pd.DataFrame(stat_rows).to_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv", index=False)
        del trained_objs, preds_cache, bundle
        gc.collect()

    # ------------------------------------------------------------------
    # PART B: Multi-Fold Subject/Block GroupKFold CV + Friedman / Wilcoxon
    # ------------------------------------------------------------------
    cv_datasets = [k for k in ("mhealth", "pamap2", "skoda", "opportunity", "lara") if k in V2_ALL_KEYS] if part in ("all", "b") else []
    for ds_key in cv_datasets:
        print("\n" + "=" * 95)
        print(f"STAGE 3 MULTI-FOLD GROUPKFOLD CV: {ds_key.upper()}")
        print("=" * 95)
        fold_f1_by_model: Dict[str, List[float]] = {m: [] for m in CV_MODELS}
        ds_disp = ds_key
        for fid, b_fold in enumerate(get_v2_cv_folds(ds_key)):
            ds_disp = b_fold.metadata["display_name"]
            for m_name in CV_MODELS:
                if m_name in CLASSICAL_MODELS:
                    _, _, _, info, _, _ = _train_and_eval_classical(b_fold, m_name, seed=42)
                else:
                    _, _, info, _ = _train_and_eval_neural(b_fold, m_name, seed=42, epochs=16, patience=4)
                fold_f1_by_model[m_name].append(float(info["macro_f1"]))
                cv_rows.append({
                    "dataset_key": ds_key,
                    "dataset": ds_disp,
                    "fold": fid,
                    "model": m_name,
                    "val_macro_f1": round(info["val_macro_f1"], 6),
                    "macro_f1": round(info["macro_f1"], 6),
                    "balanced_accuracy": round(info["balanced_accuracy"], 6),
                    "min_class_recall": round(info["min_class_recall"], 6),
                })
                print(f"  [Fold {fid}] {m_name:22s} | MacroF1={info['macro_f1']:.4f} | MinRec={info['min_class_recall']:.4f}")
            del b_fold
            gc.collect()

        n_folds = len(fold_f1_by_model["PhysGuard-CfC"])
        arrays = [np.asarray(fold_f1_by_model[m]) for m in CV_MODELS]
        if n_folds >= 3:
            chi2_f, p_fried = friedmanchisquare(*arrays)
            stat_rows.append({
                "test_type": "Friedman_CV",
                "dataset": ds_disp,
                "comparison": f"All {len(CV_MODELS)} models",
                "n_samples_or_folds": n_folds,
                "stat_val": f"chi2={chi2_f:.4f}",
                "p_value": float(p_fried),
                "significant_005": bool(p_fried < 0.05),
            })
            pg_vec = np.asarray(fold_f1_by_model["PhysGuard-CfC"])
            for m_other in CV_MODELS:
                if m_other == "PhysGuard-CfC":
                    continue
                ov = np.asarray(fold_f1_by_model[m_other])
                diff = pg_vec - ov
                if np.all(diff == 0):
                    w_stat, p_wil = 0.0, 1.0
                else:
                    w_stat, p_wil = wilcoxon(pg_vec, ov)
                stat_rows.append({
                    "test_type": "Wilcoxon_CV",
                    "dataset": ds_disp,
                    "comparison": f"PhysGuard-CfC vs {m_other}",
                    "n_samples_or_folds": n_folds,
                    "stat_val": f"W={w_stat:.2f}, d={np.mean(diff):+.4f}",
                    "p_value": float(p_wil),
                    "significant_005": bool(p_wil < 0.05),
                })
        pd.DataFrame(cv_rows).to_csv(RESULTS_V2_DIR / "v2_groupkfold_cv.csv", index=False)
        pd.DataFrame(stat_rows).to_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv", index=False)

    if part in ("all", "a"):
        pd.DataFrame(main_rows).to_csv(RESULTS_V2_DIR / "v2_main_benchmark.csv", index=False)
        pd.DataFrame(stress_rows).to_csv(RESULTS_V2_DIR / "v2_stress_test.csv", index=False)
        pd.DataFrame(gate_rows).to_csv(RESULTS_V2_DIR / "v2_gate_diagnostics.csv", index=False)
        pd.DataFrame(ergo_rows).to_csv(RESULTS_V2_DIR / "v2_industrial_ergonomics.csv", index=False)
    if part in ("all", "b"):
        pd.DataFrame(cv_rows).to_csv(RESULTS_V2_DIR / "v2_groupkfold_cv.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv", index=False)
    print(f"\nSaved Stage 3 CSV outputs (part={part}) in results_v2/!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 3 SOTA Benchmark & CV")
    parser.add_argument("--part", choices=["all", "a", "b"], default="all")
    args = parser.parse_args()
    main(part=args.part)
