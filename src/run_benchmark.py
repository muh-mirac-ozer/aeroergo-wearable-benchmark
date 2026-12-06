"""Phase 3 benchmark & ablation orchestrator across UCI HAR, mHealth, and PAMAP2."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    UCI_HAR_DIR,
    configure_runtime,
)
from src.data import (
    ChannelScaler,
    DatasetBundle,
    compute_class_weights,
    load_mhealth,
    load_pamap2,
    load_uci_har,
    to_sklearn_class_weight,
)
from src.features import extract_window_features, get_extracted_feature_names
from src.models import (
    BaselineLSTM,
    CLASSICAL_MODEL_NAMES,
    HybridCNNCfC,
    build_classical_model,
    classical_model_size_kb,
    count_classical_params,
)
from src.training import (
    compute_classification_metrics,
    count_torch_params,
    measure_classical_latency,
    measure_torch_latency,
    predict_torch,
    set_seed,
    torch_model_size_kb,
    train_torch_model,
)

SUMMARY_CSV = RESULTS_DIR / "benchmark_summary.csv"
PER_CLASS_CSV = RESULTS_DIR / "per_class_recall.csv"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"


def _load_uci_561_names() -> List[str]:
    feat_file = UCI_HAR_DIR / "features.txt"
    df = pd.read_csv(feat_file, sep=r"\s+", header=None, names=["idx", "name"])
    return [f"{r.idx}_{r.name}" for r in df.itertuples(index=False)]


def _load_existing_keys() -> set[Tuple[str, str, str, str, bool, str]]:
    if not SUMMARY_CSV.exists():
        return set()
    df = pd.read_csv(SUMMARY_CSV)
    keys = set()
    for r in df.itertuples(index=False):
        keys.add((str(r.dataset), str(r.model), str(r.representation), str(r.scaler), bool(r.include_hr), str(r.weight_strategy)))
    return keys


def _append_rows(summary_row: Dict[str, Any], per_class_rows: List[Dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_sum = pd.DataFrame([summary_row])
    df_sum.to_csv(SUMMARY_CSV, mode="a", header=not SUMMARY_CSV.exists(), index=False)

    df_pc = pd.DataFrame(per_class_rows)
    df_pc.to_csv(PER_CLASS_CSV, mode="a", header=not PER_CLASS_CSV.exists(), index=False)


def _unscale_pool(X_scaled: np.ndarray, scaler: ChannelScaler, max_n: int = 300) -> np.ndarray:
    sub = X_scaled[:max_n]
    return np.ascontiguousarray(sub * scaler.scale_ + scaler.center_, dtype=np.float32)


def _extract_and_scale_features(
    bundle: DatasetBundle,
    scaler_type: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, ChannelScaler, List[str]]:
    F_tr = extract_window_features(bundle.train.X)
    F_va = extract_window_features(bundle.val.X)
    F_te = extract_window_features(bundle.test.X)
    feat_scaler = ChannelScaler(scaler_type=scaler_type).fit(F_tr)
    F_tr = feat_scaler.transform(F_tr, inplace=True)
    F_va = feat_scaler.transform(F_va, inplace=True)
    F_te = feat_scaler.transform(F_te, inplace=True)
    feat_names = get_extracted_feature_names(bundle.channel_names)
    return F_tr, F_va, F_te, feat_scaler, feat_names


def _make_torch_model(model_name: str, in_channels: int, num_classes: int) -> Tuple[torch.nn.Module, str, Dict[str, Any]]:
    if model_name == "CausalLSTM":
        kwargs = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.25,
            "bidirectional": False,
        }
        return BaselineLSTM(**kwargs), "BaselineLSTM", kwargs
    if model_name == "BiLSTM":
        kwargs = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.25,
            "bidirectional": True,
        }
        return BaselineLSTM(**kwargs), "BaselineLSTM", kwargs
    if model_name == "HybridCNNCfC":
        kwargs = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "cfc_units": 48,
            "cfc_out": 24,
            "dropout": 0.2,
            "seed": RANDOM_SEED,
        }
        return HybridCNNCfC(**kwargs), "HybridCNNCfC", kwargs
    raise ValueError(f"Unknown DL model '{model_name}'")


def _run_classical_experiment(
    dataset_key: str,
    bundle: DatasetBundle,
    model_name: str,
    representation: str,
    X_tr_f: np.ndarray,
    X_va_f: np.ndarray,
    X_te_f: np.ndarray,
    feat_scaler: ChannelScaler,
    signal_scaler: Optional[ChannelScaler],
    raw_pool: np.ndarray,
    use_extractor: bool,
    feature_names: List[str],
    weight_strategy: str,
    experiment_group: str,
    include_hr: bool,
    existing_keys: set,
    skip_existing: bool,
    best_trackers: Dict[str, Dict[str, Any]],
) -> Tuple[float, np.ndarray]:
    run_key = (bundle.name, model_name, representation, bundle.scaler_type, bool(include_hr), weight_strategy)
    if skip_existing and run_key in existing_keys:
        df = pd.read_csv(SUMMARY_CSV)
        m = df[
            (df["dataset"] == bundle.name)
            & (df["model"] == model_name)
            & (df["representation"] == representation)
            & (df["scaler"] == bundle.scaler_type)
            & (df["include_hr"] == bool(include_hr))
            & (df["weight_strategy"] == weight_strategy)
        ]
        print(f"  [SKIP] {run_key}")
        return float(m["val_macro_f1"].iloc[-1]), np.array([], dtype=np.int64)

    cw_dict = None
    if weight_strategy != "none":
        w_arr = compute_class_weights(bundle.train.y, bundle.num_classes, strategy=weight_strategy, beta=0.999)
        cw_dict = to_sklearn_class_weight(w_arr)

    clf = build_classical_model(model_name, class_weight_dict=cw_dict, seed=RANDOM_SEED)
    t0 = time.perf_counter()
    clf.fit(X_tr_f, bundle.train.y)
    train_time = float(time.perf_counter() - t0)

    va_pred = clf.predict(X_va_f)
    va_summary, _, _ = compute_classification_metrics(bundle.val.y, va_pred, bundle.class_names)

    te_pred = clf.predict(X_te_f)
    te_summary, te_per_class, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)

    lat = measure_classical_latency(
        clf,
        signal_scaler=signal_scaler,
        feat_scaler=feat_scaler,
        X_raw_pool=raw_pool,
        use_extractor=use_extractor,
        warmup=50,
        n_runs=300,
    )
    n_params = count_classical_params(clf)
    size_kb = classical_model_size_kb(clf)

    summary_row = {
        "dataset": bundle.name,
        "model": model_name,
        "representation": representation,
        "scaler": bundle.scaler_type,
        "include_hr": bool(include_hr),
        "weight_strategy": weight_strategy,
        "experiment_group": experiment_group,
        "val_macro_f1": round(va_summary["macro_f1"], 6),
        "accuracy": round(te_summary["accuracy"], 6),
        "balanced_accuracy": round(te_summary["balanced_accuracy"], 6),
        "macro_f1": round(te_summary["macro_f1"], 6),
        "weighted_f1": round(te_summary["weighted_f1"], 6),
        "min_class_recall": round(te_summary["min_class_recall"], 6),
        "min_class_name": te_summary["min_class_name"],
        "latency_e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
        "latency_e2e_p95_ms": round(lat["latency_e2e_p95_ms"], 4),
        "latency_pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
        "latency_pred_p95_ms": round(lat["latency_pred_p95_ms"], 4),
        "num_params": n_params,
        "model_size_kb": round(size_kb, 2),
        "train_time_sec": round(train_time, 2),
        "best_epoch": 0,
    }
    pc_rows = [
        {
            "dataset": bundle.name,
            "model": model_name,
            "representation": representation,
            "scaler": bundle.scaler_type,
            "include_hr": bool(include_hr),
            "weight_strategy": weight_strategy,
            "experiment_group": experiment_group,
            **r,
        }
        for r in te_per_class
    ]
    _append_rows(summary_row, pc_rows)
    existing_keys.add(run_key)

    print(
        f"  [{experiment_group}] {model_name:20s} | rep={representation:20s} | {bundle.scaler_type:8s} | {weight_strategy:16s} "
        f"| valF1={va_summary['macro_f1']:.4f} | testMacroF1={te_summary['macro_f1']:.4f} "
        f"| balAcc={te_summary['balanced_accuracy']:.4f} | minRec={te_summary['min_class_recall']:.4f} "
        f"| e2e_p50={lat['latency_e2e_p50_ms']:.3f}ms | {size_kb:.1f}KB"
    )

    # Save best classical model per representation family strictly via val_macro_f1
    family_key = "classical_561" if representation == "official_561_tabular" else "classical_extracted"
    prev_best = best_trackers.get(family_key, {}).get("val_macro_f1", -1.0)
    if va_summary["macro_f1"] > prev_best:
        model_dir = MODELS_DIR / dataset_key
        model_dir.mkdir(parents=True, exist_ok=True)
        fname = "best_classical_561.joblib" if family_key == "classical_561" else "best_classical_extracted.joblib"
        joblib.dump(
            {
                "model": clf,
                "model_name": model_name,
                "representation": representation,
                "scaler_type": bundle.scaler_type,
                "include_hr": bool(include_hr),
                "weight_strategy": weight_strategy,
                "signal_scaler": signal_scaler,
                "feat_scaler": feat_scaler,
                "feature_names": feature_names,
                "channel_names": bundle.channel_names,
                "class_names": bundle.class_names,
                "val_macro_f1": va_summary["macro_f1"],
                "test_metrics": te_summary,
            },
            model_dir / fname,
            compress=3,
        )
        best_trackers[family_key] = {
            "val_macro_f1": va_summary["macro_f1"],
            "test_macro_f1": te_summary["macro_f1"],
            "model_name": f"{model_name} ({representation})",
            "y_pred": te_pred,
        }

    # Track overall winning classical model for confusion matrix plot (using extracted/561)
    ch_tag = f", {'28ch +HR' if include_hr else '27 IMU'}" if dataset_key == "pamap2" else ""
    overall_prev = best_trackers.get("overall_classical", {}).get("val_macro_f1", -1.0)
    if va_summary["macro_f1"] > overall_prev:
        best_trackers["overall_classical"] = {
            "val_macro_f1": va_summary["macro_f1"],
            "test_macro_f1": te_summary["macro_f1"],
            "model_name": f"{model_name} ({weight_strategy}, {bundle.scaler_type}{ch_tag})",
            "y_pred": te_pred,
        }

    return va_summary["macro_f1"], te_pred


def _run_dl_experiment(
    dataset_key: str,
    bundle: DatasetBundle,
    model_name: str,
    raw_pool: np.ndarray,
    weight_strategy: str,
    experiment_group: str,
    include_hr: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    existing_keys: set,
    skip_existing: bool,
    best_trackers: Dict[str, Dict[str, Any]],
) -> Tuple[float, np.ndarray]:
    representation = "raw_timeseries"
    run_key = (bundle.name, model_name, representation, bundle.scaler_type, bool(include_hr), weight_strategy)
    if skip_existing and run_key in existing_keys:
        df = pd.read_csv(SUMMARY_CSV)
        m = df[
            (df["dataset"] == bundle.name)
            & (df["model"] == model_name)
            & (df["representation"] == representation)
            & (df["scaler"] == bundle.scaler_type)
            & (df["include_hr"] == bool(include_hr))
            & (df["weight_strategy"] == weight_strategy)
        ]
        print(f"  [SKIP] {run_key}")
        return float(m["val_macro_f1"].iloc[-1]), np.array([], dtype=np.int64)

    set_seed(RANDOM_SEED, num_threads=4)
    in_channels = len(bundle.channel_names)
    model, model_cls_name, model_kwargs = _make_torch_model(model_name, in_channels, bundle.num_classes)

    print(f"  -> Training {model_name} | {bundle.name} | {bundle.scaler_type} | HR={include_hr} | weight={weight_strategy}")
    model, train_info = train_torch_model(
        model=model,
        train_split=bundle.train,
        val_split=bundle.val,
        num_classes=bundle.num_classes,
        weight_strategy=weight_strategy,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=1e-4,
        patience=patience,
        seed=RANDOM_SEED,
    )

    te_pred = predict_torch(model, bundle.test.X, batch_size=256)
    te_summary, te_per_class, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)

    lat = measure_torch_latency(
        model=model,
        signal_scaler=bundle.scaler,
        X_raw_pool=raw_pool,
        warmup=50,
        n_runs=300,
    )
    n_params = count_torch_params(model)
    size_kb = torch_model_size_kb(model)

    summary_row = {
        "dataset": bundle.name,
        "model": model_name,
        "representation": representation,
        "scaler": bundle.scaler_type,
        "include_hr": bool(include_hr),
        "weight_strategy": weight_strategy,
        "experiment_group": experiment_group,
        "val_macro_f1": round(train_info["best_val_macro_f1"], 6),
        "accuracy": round(te_summary["accuracy"], 6),
        "balanced_accuracy": round(te_summary["balanced_accuracy"], 6),
        "macro_f1": round(te_summary["macro_f1"], 6),
        "weighted_f1": round(te_summary["weighted_f1"], 6),
        "min_class_recall": round(te_summary["min_class_recall"], 6),
        "min_class_name": te_summary["min_class_name"],
        "latency_e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
        "latency_e2e_p95_ms": round(lat["latency_e2e_p95_ms"], 4),
        "latency_pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
        "latency_pred_p95_ms": round(lat["latency_pred_p95_ms"], 4),
        "num_params": n_params,
        "model_size_kb": round(size_kb, 2),
        "train_time_sec": round(train_info["train_time_sec"], 2),
        "best_epoch": int(train_info["best_epoch"]),
    }
    pc_rows = [
        {
            "dataset": bundle.name,
            "model": model_name,
            "representation": representation,
            "scaler": bundle.scaler_type,
            "include_hr": bool(include_hr),
            "weight_strategy": weight_strategy,
            "experiment_group": experiment_group,
            **r,
        }
        for r in te_per_class
    ]
    _append_rows(summary_row, pc_rows)
    existing_keys.add(run_key)

    print(
        f"  [{experiment_group}] {model_name:20s} | {bundle.scaler_type:8s} | HR={str(include_hr):5s} | {weight_strategy:16s} "
        f"| valF1={train_info['best_val_macro_f1']:.4f} | testMacroF1={te_summary['macro_f1']:.4f} "
        f"| balAcc={te_summary['balanced_accuracy']:.4f} | minRec={te_summary['min_class_recall']:.4f} "
        f"| e2e_p50={lat['latency_e2e_p50_ms']:.3f}ms | params={n_params} | {size_kb:.1f}KB"
    )

    family_map = {
        "CausalLSTM": "best_causal_lstm.pt",
        "BiLSTM": "best_bilstm.pt",
        "HybridCNNCfC": "best_hybrid_cnn_cfc.pt",
    }
    family_key = f"dl_{model_name}"
    prev_best = best_trackers.get(family_key, {}).get("val_macro_f1", -1.0)
    if train_info["best_val_macro_f1"] > prev_best:
        model_dir = MODELS_DIR / dataset_key
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_name": model_name,
                "model_class": model_cls_name,
                "model_kwargs": model_kwargs,
                "scaler_type": bundle.scaler_type,
                "scaler_center": bundle.scaler.center_,
                "scaler_scale": bundle.scaler.scale_,
                "include_hr": bool(include_hr),
                "weight_strategy": weight_strategy,
                "channel_names": bundle.channel_names,
                "class_names": bundle.class_names,
                "val_macro_f1": train_info["best_val_macro_f1"],
                "test_metrics": te_summary,
            },
            model_dir / family_map[model_name],
        )
        ch_tag = f", {'28ch +HR' if include_hr else '27 IMU'}" if dataset_key == "pamap2" else ""
        best_trackers[family_key] = {
            "val_macro_f1": train_info["best_val_macro_f1"],
            "test_macro_f1": te_summary["macro_f1"],
            "model_name": f"{model_name} ({weight_strategy}, {bundle.scaler_type}{ch_tag})",
            "y_pred": te_pred,
        }

    ch_tag = f", {'28ch +HR' if include_hr else '27 IMU'}" if dataset_key == "pamap2" else ""
    overall_prev = best_trackers.get("overall_dl", {}).get("val_macro_f1", -1.0)
    if train_info["best_val_macro_f1"] > overall_prev:
        best_trackers["overall_dl"] = {
            "val_macro_f1": train_info["best_val_macro_f1"],
            "test_macro_f1": te_summary["macro_f1"],
            "model_name": f"{model_name} ({weight_strategy}, {bundle.scaler_type}{ch_tag})",
            "y_pred": te_pred,
        }

    return train_info["best_val_macro_f1"], te_pred


def _save_winner_predictions(dataset_key: str, y_true: np.ndarray, best_trackers: Dict[str, Dict[str, Any]]) -> None:
    if "overall_classical" not in best_trackers or "overall_dl" not in best_trackers:
        return
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "y_true": y_true,
        "best_classical_name": np.array(best_trackers["overall_classical"]["model_name"]),
        "best_classical_pred": best_trackers["overall_classical"]["y_pred"],
        "best_dl_name": np.array(best_trackers["overall_dl"]["model_name"]),
        "best_dl_pred": best_trackers["overall_dl"]["y_pred"],
    }
    if "dl_HybridCNNCfC" in best_trackers:
        payload["best_ncp_name"] = np.array(best_trackers["dl_HybridCNNCfC"]["model_name"])
        payload["best_ncp_pred"] = best_trackers["dl_HybridCNNCfC"]["y_pred"]
    np.savez_compressed(PREDICTIONS_DIR / f"{dataset_key}_winners.npz", **payload)


def run_uci_har(existing_keys: set, skip_existing: bool) -> None:
    print("\n" + "=" * 96)
    print("RUNNING BENCHMARK: UCI HAR (50 Hz, 128x9 + 561 tabular, 6 classes)")
    print("=" * 96)
    bundle = load_uci_har(scaler_type="standard", include_tabular=True)
    raw_sig_pool = _unscale_pool(bundle.test.X, bundle.scaler)
    raw_tab_pool = _unscale_pool(bundle.test.X_tabular, bundle.tabular_scaler)
    uci_561_names = _load_uci_561_names()
    F_tr, F_va, F_te, ext_scaler, ext_names = _extract_and_scale_features(bundle, "standard")
    best_trackers: Dict[str, Dict[str, Any]] = {}

    for ws in ["none", "effective_number"]:
        for m in CLASSICAL_MODEL_NAMES:
            _run_classical_experiment(
                "uci_har", bundle, m, "official_561_tabular",
                bundle.train.X_tabular, bundle.val.X_tabular, bundle.test.X_tabular,
                bundle.tabular_scaler, None, raw_tab_pool, False, uci_561_names,
                ws, "A_main_benchmark", False, existing_keys, skip_existing, best_trackers
            )
            _run_classical_experiment(
                "uci_har", bundle, m, "extracted_features",
                F_tr, F_va, F_te,
                ext_scaler, bundle.scaler, raw_sig_pool, True, ext_names,
                ws, "A_main_benchmark", False, existing_keys, skip_existing, best_trackers
            )
        for dl_m in ["CausalLSTM", "BiLSTM", "HybridCNNCfC"]:
            _run_dl_experiment(
                "uci_har", bundle, dl_m, raw_sig_pool, ws, "A_main_benchmark", False,
                epochs=30, batch_size=128, lr=2e-3, patience=7,
                existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
            )

    _save_winner_predictions("uci_har", bundle.test.y, best_trackers)
    del bundle, F_tr, F_va, F_te
    gc.collect()


def _select_best_classical_on_val(
    val_scores_by_model: Dict[str, float],
    dataset_name: str,
) -> str:
    if val_scores_by_model:
        return max(val_scores_by_model.items(), key=lambda kv: kv[1])[0]
    df = pd.read_csv(SUMMARY_CSV)
    sub = df[
        (df["dataset"] == dataset_name)
        & (df["representation"] == "extracted_features")
        & (df["scaler"] == "standard")
        & (~df["include_hr"])
        & (df["experiment_group"] == "A_main_benchmark")
    ]
    best_row = sub.sort_values("val_macro_f1", ascending=False).iloc[0]
    return str(best_row["model"])


def run_mhealth(existing_keys: set, skip_existing: bool) -> None:
    print("\n" + "=" * 96)
    print("RUNNING BENCHMARK: mHealth (50 Hz, 128x23, 12 classes)")
    print("=" * 96)
    bundle = load_mhealth(scaler_type="standard")
    raw_pool = _unscale_pool(bundle.test.X, bundle.scaler)
    F_tr, F_va, F_te, ext_scaler, ext_names = _extract_and_scale_features(bundle, "standard")
    best_trackers: Dict[str, Dict[str, Any]] = {}
    val_scores_classical: Dict[str, float] = {}

    # Group A: Main benchmark (none + effective_number)
    for ws in ["none", "effective_number"]:
        for m in CLASSICAL_MODEL_NAMES:
            vf1, _ = _run_classical_experiment(
                "mhealth", bundle, m, "extracted_features",
                F_tr, F_va, F_te,
                ext_scaler, bundle.scaler, raw_pool, True, ext_names,
                ws, "A_main_benchmark", False, existing_keys, skip_existing, best_trackers
            )
            val_scores_classical[m] = max(val_scores_classical.get(m, -1.0), vf1)
        for dl_m in ["CausalLSTM", "BiLSTM", "HybridCNNCfC"]:
            _run_dl_experiment(
                "mhealth", bundle, dl_m, raw_pool, ws, "A_main_benchmark", False,
                epochs=30, batch_size=128, lr=2e-3, patience=7,
                existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
            )

    best_classical = _select_best_classical_on_val(val_scores_classical, bundle.name)
    print(f"\n  [Selection via val_macro_f1] Best classical for Group B/C on mHealth: {best_classical}")

    # Group B: Weighting ablation (inverse, sqrt_inverse; none & effective_number reused from Group A)
    for ws in ["inverse", "sqrt_inverse"]:
        _run_classical_experiment(
            "mhealth", bundle, best_classical, "extracted_features",
            F_tr, F_va, F_te,
            ext_scaler, bundle.scaler, raw_pool, True, ext_names,
            ws, "B_weighting_ablation", False, existing_keys, skip_existing, best_trackers
        )
        for dl_m in ["CausalLSTM", "HybridCNNCfC"]:
            _run_dl_experiment(
                "mhealth", bundle, dl_m, raw_pool, ws, "B_weighting_ablation", False,
                epochs=30, batch_size=128, lr=2e-3, patience=7,
                existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
            )

    del bundle, F_tr, F_va, F_te
    gc.collect()

    # Group C: Scaler ablation (RobustScaler, effective_number)
    bundle_rob = load_mhealth(scaler_type="robust")
    raw_pool_rob = _unscale_pool(bundle_rob.test.X, bundle_rob.scaler)
    F_tr_r, F_va_r, F_te_r, ext_scaler_r, ext_names_r = _extract_and_scale_features(bundle_rob, "robust")
    _run_classical_experiment(
        "mhealth", bundle_rob, best_classical, "extracted_features",
        F_tr_r, F_va_r, F_te_r,
        ext_scaler_r, bundle_rob.scaler, raw_pool_rob, True, ext_names_r,
        "effective_number", "C_scaler_ablation", False, existing_keys, skip_existing, best_trackers
    )
    _run_dl_experiment(
        "mhealth", bundle_rob, "HybridCNNCfC", raw_pool_rob, "effective_number", "C_scaler_ablation", False,
        epochs=30, batch_size=128, lr=2e-3, patience=7,
        existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
    )

    _save_winner_predictions("mhealth", bundle_rob.test.y, best_trackers)
    del bundle_rob, F_tr_r, F_va_r, F_te_r
    gc.collect()


def run_pamap2(existing_keys: set, skip_existing: bool) -> None:
    print("\n" + "=" * 96)
    print("RUNNING BENCHMARK: PAMAP2 Protocol (100 Hz, 200x27 IMU, 12 classes; Optional & 109 excluded)")
    print("=" * 96)
    bundle = load_pamap2(scaler_type="standard", include_heart_rate=False)
    raw_pool = _unscale_pool(bundle.test.X, bundle.scaler)
    F_tr, F_va, F_te, ext_scaler, ext_names = _extract_and_scale_features(bundle, "standard")
    best_trackers: Dict[str, Dict[str, Any]] = {}
    val_scores_classical: Dict[str, float] = {}

    # Group A: Main benchmark (none + effective_number)
    for ws in ["none", "effective_number"]:
        for m in CLASSICAL_MODEL_NAMES:
            vf1, _ = _run_classical_experiment(
                "pamap2", bundle, m, "extracted_features",
                F_tr, F_va, F_te,
                ext_scaler, bundle.scaler, raw_pool, True, ext_names,
                ws, "A_main_benchmark", False, existing_keys, skip_existing, best_trackers
            )
            val_scores_classical[m] = max(val_scores_classical.get(m, -1.0), vf1)
        for dl_m in ["CausalLSTM", "BiLSTM", "HybridCNNCfC"]:
            _run_dl_experiment(
                "pamap2", bundle, dl_m, raw_pool, ws, "A_main_benchmark", False,
                epochs=25, batch_size=256, lr=2e-3, patience=6,
                existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
            )

    best_classical = _select_best_classical_on_val(val_scores_classical, bundle.name)
    print(f"\n  [Selection via val_macro_f1] Best classical for Group B/C on PAMAP2: {best_classical}")

    # Group B: Weighting ablation (inverse, sqrt_inverse)
    for ws in ["inverse", "sqrt_inverse"]:
        _run_classical_experiment(
            "pamap2", bundle, best_classical, "extracted_features",
            F_tr, F_va, F_te,
            ext_scaler, bundle.scaler, raw_pool, True, ext_names,
            ws, "B_weighting_ablation", False, existing_keys, skip_existing, best_trackers
        )
        for dl_m in ["CausalLSTM", "HybridCNNCfC"]:
            _run_dl_experiment(
                "pamap2", bundle, dl_m, raw_pool, ws, "B_weighting_ablation", False,
                epochs=25, batch_size=256, lr=2e-3, patience=6,
                existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
            )

    y_test_ref = bundle.test.y.copy()
    del bundle, F_tr, F_va, F_te
    gc.collect()

    # Group C1: Scaler ablation (RobustScaler, 27 IMU, effective_number)
    bundle_rob = load_pamap2(scaler_type="robust", include_heart_rate=False)
    raw_pool_rob = _unscale_pool(bundle_rob.test.X, bundle_rob.scaler)
    F_tr_r, F_va_r, F_te_r, ext_scaler_r, ext_names_r = _extract_and_scale_features(bundle_rob, "robust")
    _run_classical_experiment(
        "pamap2", bundle_rob, best_classical, "extracted_features",
        F_tr_r, F_va_r, F_te_r,
        ext_scaler_r, bundle_rob.scaler, raw_pool_rob, True, ext_names_r,
        "effective_number", "C_scaler_ablation", False, existing_keys, skip_existing, best_trackers
    )
    _run_dl_experiment(
        "pamap2", bundle_rob, "HybridCNNCfC", raw_pool_rob, "effective_number", "C_scaler_ablation", False,
        epochs=25, batch_size=256, lr=2e-3, patience=6,
        existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
    )
    del bundle_rob, F_tr_r, F_va_r, F_te_r
    gc.collect()

    # Group C2: Optional HR ablation (StandardScaler, 28 ch +HR, effective_number)
    bundle_hr = load_pamap2(scaler_type="standard", include_heart_rate=True)
    raw_pool_hr = _unscale_pool(bundle_hr.test.X, bundle_hr.scaler)
    F_tr_h, F_va_h, F_te_h, ext_scaler_h, ext_names_h = _extract_and_scale_features(bundle_hr, "standard")
    _run_classical_experiment(
        "pamap2", bundle_hr, best_classical, "extracted_features",
        F_tr_h, F_va_h, F_te_h,
        ext_scaler_h, bundle_hr.scaler, raw_pool_hr, True, ext_names_h,
        "effective_number", "C_hr_ablation", True, existing_keys, skip_existing, best_trackers
    )
    _run_dl_experiment(
        "pamap2", bundle_hr, "HybridCNNCfC", raw_pool_hr, "effective_number", "C_hr_ablation", True,
        epochs=25, batch_size=256, lr=2e-3, patience=6,
        existing_keys=existing_keys, skip_existing=skip_existing, best_trackers=best_trackers
    )

    _save_winner_predictions("pamap2", y_test_ref, best_trackers)
    del bundle_hr, F_tr_h, F_va_h, F_te_h
    gc.collect()


def _update_row_latency(df: pd.DataFrame, mask: pd.Series, lat: Dict[str, float]) -> int:
    n_matched = int(mask.sum())
    if n_matched > 0:
        df.loc[mask, "latency_e2e_p50_ms"] = round(lat["latency_e2e_p50_ms"], 4)
        df.loc[mask, "latency_e2e_p95_ms"] = round(lat["latency_e2e_p95_ms"], 4)
        df.loc[mask, "latency_pred_p50_ms"] = round(lat["latency_pred_p50_ms"], 4)
        df.loc[mask, "latency_pred_p95_ms"] = round(lat["latency_pred_p95_ms"], 4)
    return n_matched


def retime_non_pamap2_latencies() -> None:
    """Re-time saved UCI HAR & mHealth models and any anomalous rows with single-loop latency."""
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Missing summary CSV: {SUMMARY_CSV}")

    df = pd.read_csv(SUMMARY_CSV)
    print("\n" + "=" * 96)
    print("RE-TIMING SAVED UCI HAR & mHealth MODELS + ANOMALOUS ROWS (SINGLE-LOOP, 1-THREAD)")
    print("=" * 96)

    # 1. UCI HAR — track updated indices so ALL UCI_HAR rows use single-loop single-thread timing
    uci_updated = set()
    uci_bundle = load_uci_har(scaler_type="standard", include_tabular=True)
    uci_sig_pool = _unscale_pool(uci_bundle.test.X, uci_bundle.scaler)
    uci_tab_pool = _unscale_pool(uci_bundle.test.X_tabular, uci_bundle.tabular_scaler)
    uci_F_tr, _, _, uci_ext_scaler, _ = _extract_and_scale_features(uci_bundle, "standard")

    for fname in ["best_classical_561.joblib", "best_classical_extracted.joblib"]:
        p = MODELS_DIR / "uci_har" / fname
        if p.exists():
            obj = joblib.load(p)
            use_ext = obj["representation"] == "extracted_features"
            lat = measure_classical_latency(
                obj["model"],
                signal_scaler=obj["signal_scaler"],
                feat_scaler=obj["feat_scaler"],
                X_raw_pool=uci_sig_pool if use_ext else uci_tab_pool,
                use_extractor=use_ext,
            )
            mask = (
                (df["dataset"] == "UCI_HAR")
                & (df["model"] == obj["model_name"])
                & (df["representation"] == obj["representation"])
                & (df["scaler"] == obj["scaler_type"])
                & (df["weight_strategy"] == obj["weight_strategy"])
            )
            _update_row_latency(df, mask, lat)
            uci_updated.update(df.index[mask].tolist())
            print(f"  [UCI_HAR saved] {obj['model_name']} ({obj['representation']}): pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}")

    for fname in ["best_causal_lstm.pt", "best_bilstm.pt", "best_hybrid_cnn_cfc.pt"]:
        p = MODELS_DIR / "uci_har" / fname
        if p.exists():
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            cls_map = {"BaselineLSTM": BaselineLSTM, "HybridCNNCfC": HybridCNNCfC}
            m = cls_map[ckpt["model_class"]](**ckpt["model_kwargs"])
            m.load_state_dict(ckpt["state_dict"])
            lat = measure_torch_latency(m, uci_bundle.scaler, uci_sig_pool)
            mask = (
                (df["dataset"] == "UCI_HAR")
                & (df["model"] == ckpt["model_name"])
                & (df["scaler"] == ckpt["scaler_type"])
                & (df["weight_strategy"] == ckpt["weight_strategy"])
            )
            _update_row_latency(df, mask, lat)
            uci_updated.update(df.index[mask].tolist())
            print(f"  [UCI_HAR saved] {ckpt['model_name']} ({ckpt['weight_strategy']}): pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}")

    uci_rest = df[(df["dataset"] == "UCI_HAR") & (~df.index.isin(uci_updated))]
    for idx in uci_rest.index:
        row = df.loc[idx]
        if row["representation"] == "raw_timeseries":
            m, _, _ = _make_torch_model(str(row["model"]), len(uci_bundle.channel_names), uci_bundle.num_classes)
            lat = measure_torch_latency(m, uci_bundle.scaler, uci_sig_pool)
        else:
            use_ext = row["representation"] == "extracted_features"
            X_fit = uci_F_tr if use_ext else uci_bundle.train.X_tabular
            cw = None if row["weight_strategy"] == "none" else to_sklearn_class_weight(
                compute_class_weights(uci_bundle.train.y, uci_bundle.num_classes, strategy=str(row["weight_strategy"]), beta=0.999)
            )
            clf = build_classical_model(str(row["model"]), class_weight_dict=cw, seed=RANDOM_SEED)
            clf.fit(X_fit, uci_bundle.train.y)
            lat = measure_classical_latency(
                clf,
                signal_scaler=uci_bundle.scaler if use_ext else None,
                feat_scaler=uci_ext_scaler if use_ext else uci_bundle.tabular_scaler,
                X_raw_pool=uci_sig_pool if use_ext else uci_tab_pool,
                use_extractor=use_ext,
            )
        _update_row_latency(df, df.index == idx, lat)
        print(f"  [UCI_HAR uniform] {row['model']} ({row['representation']}, {row['weight_strategy']}): pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}")

    del uci_bundle, uci_F_tr
    gc.collect()

    # 2. mHealth — track updated indices so ALL mHealth rows use single-loop single-thread timing
    mh_updated = set()
    mh_std = load_mhealth(scaler_type="standard")
    mh_pool_std = _unscale_pool(mh_std.test.X, mh_std.scaler)
    mh_F_tr_std, _, _, mh_ext_std, _ = _extract_and_scale_features(mh_std, "standard")

    mh_rob = load_mhealth(scaler_type="robust")
    mh_pool_rob = _unscale_pool(mh_rob.test.X, mh_rob.scaler)
    mh_F_tr_rob, _, _, mh_ext_rob, _ = _extract_and_scale_features(mh_rob, "robust")

    p_mh_cls = MODELS_DIR / "mhealth" / "best_classical_extracted.joblib"
    if p_mh_cls.exists():
        obj = joblib.load(p_mh_cls)
        pool = mh_pool_rob if obj["scaler_type"] == "robust" else mh_pool_std
        lat = measure_classical_latency(
            obj["model"], signal_scaler=obj["signal_scaler"], feat_scaler=obj["feat_scaler"], X_raw_pool=pool, use_extractor=True
        )
        mask = (
            (df["dataset"] == "mHealth")
            & (df["model"] == obj["model_name"])
            & (df["scaler"] == obj["scaler_type"])
            & (df["weight_strategy"] == obj["weight_strategy"])
        )
        _update_row_latency(df, mask, lat)
        mh_updated.update(df.index[mask].tolist())
        print(f"  [mHealth saved] {obj['model_name']} ({obj['scaler_type']}): pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}")

    for fname in ["best_causal_lstm.pt", "best_bilstm.pt", "best_hybrid_cnn_cfc.pt"]:
        p = MODELS_DIR / "mhealth" / fname
        if p.exists():
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            cls_map = {"BaselineLSTM": BaselineLSTM, "HybridCNNCfC": HybridCNNCfC}
            m = cls_map[ckpt["model_class"]](**ckpt["model_kwargs"])
            m.load_state_dict(ckpt["state_dict"])
            use_rob = ckpt["scaler_type"] == "robust"
            lat = measure_torch_latency(
                m, mh_rob.scaler if use_rob else mh_std.scaler, mh_pool_rob if use_rob else mh_pool_std
            )
            mask = (
                (df["dataset"] == "mHealth")
                & (df["model"] == ckpt["model_name"])
                & (df["scaler"] == ckpt["scaler_type"])
                & (df["weight_strategy"] == ckpt["weight_strategy"])
            )
            _update_row_latency(df, mask, lat)
            mh_updated.update(df.index[mask].tolist())
            print(f"  [mHealth saved] {ckpt['model_name']} ({ckpt['scaler_type']}, {ckpt['weight_strategy']}): pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}")

    mh_rest = df[(df["dataset"] == "mHealth") & (~df.index.isin(mh_updated))]
    for idx in mh_rest.index:
        row = df.loc[idx]
        use_rob = row["scaler"] == "robust"
        b = mh_rob if use_rob else mh_std
        pool = mh_pool_rob if use_rob else mh_pool_std
        if row["representation"] == "raw_timeseries":
            m, _, _ = _make_torch_model(str(row["model"]), len(b.channel_names), b.num_classes)
            lat = measure_torch_latency(m, b.scaler, pool)
        else:
            X_fit = mh_F_tr_rob if use_rob else mh_F_tr_std
            f_sc = mh_ext_rob if use_rob else mh_ext_std
            cw = None if row["weight_strategy"] == "none" else to_sklearn_class_weight(
                compute_class_weights(b.train.y, b.num_classes, strategy=str(row["weight_strategy"]), beta=0.999)
            )
            clf = build_classical_model(str(row["model"]), class_weight_dict=cw, seed=RANDOM_SEED)
            clf.fit(X_fit, b.train.y)
            lat = measure_classical_latency(clf, signal_scaler=b.scaler, feat_scaler=f_sc, X_raw_pool=pool, use_extractor=True)
        _update_row_latency(df, df.index == idx, lat)
        print(f"  [mHealth uniform] {row['model']} ({row['scaler']}, {row['weight_strategy']}): pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}")

    assert (df["latency_pred_p50_ms"] <= df["latency_e2e_p50_ms"]).all(), "pred_p50 > e2e_p50 still exists!"
    assert (df["latency_pred_p95_ms"] <= df["latency_e2e_p95_ms"]).all(), "pred_p95 > e2e_p95 still exists!"
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"All {len(df)} rows verified: latency_pred_p50_ms <= latency_e2e_p50_ms & p95 <= p95 PASS!")


def retime_pamap2_latencies() -> None:
    """Re-time all 26 PAMAP2_Protocol rows under quiet single-loop, single-thread execution."""
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Missing summary CSV: {SUMMARY_CSV}")

    df = pd.read_csv(SUMMARY_CSV)
    print("\n" + "=" * 96)
    print("RE-TIMING ALL PAMAP2_PROTOCOL ROWS (QUIET SINGLE-LOOP, 1-THREAD)")
    print("=" * 96)

    p2_updated: set[int] = set()
    cls_map = {"BaselineLSTM": BaselineLSTM, "HybridCNNCfC": HybridCNNCfC}
    saved_pt_names = [
        "best_causal_lstm.pt",
        "best_bilstm.pt",
        "best_hybrid_cnn_cfc.pt",
        "best_hybrid_cnn_cfc_hr.pt",
    ]

    configs = [
        ("standard", False),
        ("robust", False),
        ("standard", True),
    ]

    for sc_type, inc_hr in configs:
        b = load_pamap2(scaler_type=sc_type, include_heart_rate=inc_hr)
        pool = _unscale_pool(b.test.X, b.scaler)
        F_tr, _, _, ext_sc, _ = _extract_and_scale_features(b, sc_type)

        # Check saved classical checkpoint for matching config
        p_cls = MODELS_DIR / "pamap2" / "best_classical_extracted.joblib"
        if p_cls.exists():
            obj = joblib.load(p_cls)
            if obj["scaler_type"] == sc_type and bool(obj["include_hr"]) == bool(inc_hr):
                lat = measure_classical_latency(
                    obj["model"],
                    signal_scaler=obj["signal_scaler"],
                    feat_scaler=obj["feat_scaler"],
                    X_raw_pool=pool,
                    use_extractor=True,
                )
                mask = (
                    (df["dataset"] == "PAMAP2_Protocol")
                    & (df["model"] == obj["model_name"])
                    & (df["representation"] == "extracted_features")
                    & (df["scaler"] == sc_type)
                    & (df["include_hr"].astype(bool) == bool(inc_hr))
                    & (df["weight_strategy"] == obj["weight_strategy"])
                )
                _update_row_latency(df, mask, lat)
                p2_updated.update(df.index[mask].tolist())
                print(
                    f"  [PAMAP2 saved] {obj['model_name']} ({sc_type}, hr={inc_hr}, {obj['weight_strategy']}): "
                    f"pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}"
                )

        # Check saved torch checkpoints for matching config
        for fname in saved_pt_names:
            p = MODELS_DIR / "pamap2" / fname
            if not p.exists():
                continue
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            if ckpt["scaler_type"] != sc_type or bool(ckpt["include_hr"]) != bool(inc_hr):
                continue
            m = cls_map[ckpt["model_class"]](**ckpt["model_kwargs"])
            m.load_state_dict(ckpt["state_dict"])
            lat = measure_torch_latency(m, b.scaler, pool)
            mask = (
                (df["dataset"] == "PAMAP2_Protocol")
                & (df["model"] == ckpt["model_name"])
                & (df["representation"] == "raw_timeseries")
                & (df["scaler"] == sc_type)
                & (df["include_hr"].astype(bool) == bool(inc_hr))
                & (df["weight_strategy"] == ckpt["weight_strategy"])
            )
            _update_row_latency(df, mask, lat)
            p2_updated.update(df.index[mask].tolist())
            print(
                f"  [PAMAP2 saved] {ckpt['model_name']} ({sc_type}, hr={inc_hr}, {ckpt['weight_strategy']}): "
                f"pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}"
            )

        # Re-time any remaining PAMAP2 rows matching this config
        rest = df[
            (df["dataset"] == "PAMAP2_Protocol")
            & (df["scaler"] == sc_type)
            & (df["include_hr"].astype(bool) == bool(inc_hr))
            & (~df.index.isin(p2_updated))
        ]
        for idx in rest.index:
            row = df.loc[idx]
            if row["representation"] == "raw_timeseries":
                m, _, _ = _make_torch_model(str(row["model"]), len(b.channel_names), b.num_classes)
                lat = measure_torch_latency(m, b.scaler, pool)
            else:
                cw = None if row["weight_strategy"] == "none" else to_sklearn_class_weight(
                    compute_class_weights(b.train.y, b.num_classes, strategy=str(row["weight_strategy"]), beta=0.999)
                )
                clf = build_classical_model(str(row["model"]), class_weight_dict=cw, seed=RANDOM_SEED)
                clf.fit(F_tr, b.train.y)
                lat = measure_classical_latency(
                    clf, signal_scaler=b.scaler, feat_scaler=ext_sc, X_raw_pool=pool, use_extractor=True
                )
            _update_row_latency(df, df.index == idx, lat)
            p2_updated.add(int(idx))
            print(
                f"  [PAMAP2 uniform] {row['model']} ({sc_type}, hr={inc_hr}, {row['weight_strategy']}): "
                f"pred_p50={lat['latency_pred_p50_ms']:.4f} <= e2e_p50={lat['latency_e2e_p50_ms']:.4f}"
            )

        del b, pool, F_tr, ext_sc
        gc.collect()

    p2_total = int((df["dataset"] == "PAMAP2_Protocol").sum())
    assert len(p2_updated) == p2_total, f"Expected {p2_total} PAMAP2 rows updated, got {len(p2_updated)}"
    assert (df["latency_pred_p50_ms"] <= df["latency_e2e_p50_ms"]).all(), "pred_p50 > e2e_p50 still exists!"
    assert (df["latency_pred_p95_ms"] <= df["latency_e2e_p95_ms"]).all(), "pred_p95 > e2e_p95 still exists!"
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"All {len(df)} rows verified ({len(p2_updated)} PAMAP2 rows re-timed): pred <= e2e PASS!")


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroErgo Phase 3 Benchmark Runner")
    parser.add_argument("--dataset", choices=["uci_har", "mhealth", "pamap2", "all"], default="all")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retime-non-pamap2", action="store_true", default=False)
    parser.add_argument("--retime-pamap2", action="store_true", default=False)
    args = parser.parse_args()

    configure_runtime()
    set_seed(RANDOM_SEED, num_threads=4)

    if args.retime_non_pamap2:
        retime_non_pamap2_latencies()
        return
    if args.retime_pamap2:
        retime_pamap2_latencies()
        return

    existing_keys = _load_existing_keys() if args.skip_existing else set()

    if args.dataset in ("uci_har", "all"):
        run_uci_har(existing_keys, args.skip_existing)
    if args.dataset in ("mhealth", "all"):
        run_mhealth(existing_keys, args.skip_existing)
    if args.dataset in ("pamap2", "all"):
        run_pamap2(existing_keys, args.skip_existing)

    print("\n" + "#" * 88)
    print(f"PHASE 3 RUN COMPLETE ({args.dataset}). Summary written to {SUMMARY_CSV}")
    print("#" * 88)


if __name__ == "__main__":
    main()
