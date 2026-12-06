"""Headless inference, held-out replay, stream parsing, perturbation, and shift audit engine for AeroErgo."""

from __future__ import annotations

import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src.config import (
    MHEALTH_CHANNELS,
    MHEALTH_CLASS_NAMES,
    MHEALTH_DIR,
    MHEALTH_RAW_CLASS_IDS,
    MHEALTH_SAMPLING_HZ,
    MHEALTH_STEP_SIZE,
    MHEALTH_TEST_SUBJECTS,
    MHEALTH_WINDOW_SIZE,
    MODELS_DIR,
    PAMAP2_ACTIVITY_COL,
    PAMAP2_CLASS_NAMES,
    PAMAP2_DIR,
    PAMAP2_HR_COL,
    PAMAP2_IMU_CHANNELS,
    PAMAP2_IMU_COL_INDICES,
    PAMAP2_MAX_IMU_INTERP_GAP,
    PAMAP2_RAW_CLASS_IDS,
    PAMAP2_SAMPLING_HZ,
    PAMAP2_STEP_SIZE,
    PAMAP2_TEST_SUBJECTS,
    PAMAP2_TIMESTAMP_COL,
    PAMAP2_TRAIN_SUBJECTS,
    PAMAP2_WINDOW_SIZE,
    RESULTS_DIR,
    UCI_HAR_CLASS_NAMES,
    UCI_HAR_DIR,
    UCI_HAR_RAW_CLASS_IDS,
    UCI_HAR_SAMPLING_HZ,
    UCI_HAR_SIGNAL_CHANNELS,
    UCI_HAR_STEP_SIZE,
    UCI_HAR_WINDOW_SIZE,
    configure_runtime,
)
from src.data.base import (
    ChannelScaler,
    SplitData,
    extract_pure_contiguous_blocks,
    slice_pure_windows_from_block,
)
from src.data.mhealth import _build_mhealth_split
from src.data.pamap2 import (
    _extract_subject_blocks,
    _interpolate_imu_block,
    _windows_from_blocks,
)
from src.data.uci_har import _load_raw_split
from src.features.tabular import extract_window_features
from src.models.ncp_cfc import HybridCNNCfC
from src.xai.ergonomics import RISK_MAP, RISK_TIER_NAMES

configure_runtime()

PAMAP2_28CH_NAMES: List[str] = ["heart_rate"] + list(PAMAP2_IMU_CHANNELS)

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "uci_har": {
        "display_name": "UCI HAR",
        "csv_name": "UCI_HAR",
        "hz": UCI_HAR_SAMPLING_HZ,
        "window_size": UCI_HAR_WINDOW_SIZE,
        "step_size": UCI_HAR_STEP_SIZE,
        "step_sec": UCI_HAR_STEP_SIZE / float(UCI_HAR_SAMPLING_HZ),
        "channel_names": list(UCI_HAR_SIGNAL_CHANNELS),
        "class_names": dict(UCI_HAR_CLASS_NAMES),
        "acc_cols": [6, 7, 8],          # total_acc_x, total_acc_y, total_acc_z (in g)
        "acc_to_ms2": 9.80665,
        "acc_label": "Waist Total Acc (m/s^2)",
        "sec_cols": [3, 4, 5],          # body_gyro_x, body_gyro_y, body_gyro_z (rad/s)
        "sec_label": "Waist Body Gyro (rad/s)",
        "sec_metric_name": "Body Gyro RMS",
        "sec_metric_unit": "rad/s",
        "mag_cols": [],
    },
    "mhealth": {
        "display_name": "mHealth",
        "csv_name": "mHealth",
        "hz": MHEALTH_SAMPLING_HZ,
        "window_size": MHEALTH_WINDOW_SIZE,
        "step_size": MHEALTH_STEP_SIZE,
        "step_sec": MHEALTH_STEP_SIZE / float(MHEALTH_SAMPLING_HZ),
        "channel_names": list(MHEALTH_CHANNELS),
        "class_names": dict(MHEALTH_CLASS_NAMES),
        "acc_cols": [0, 1, 2],          # chest_acc_x, chest_acc_y, chest_acc_z (m/s^2)
        "acc_to_ms2": 1.0,
        "acc_label": "Chest Acc (m/s^2)",
        "sec_cols": [3, 4],             # ecg_lead1, ecg_lead2 (mV)
        "sec_label": "ECG Lead-1 / Lead-2 (mV)",
        "sec_metric_name": "ECG Lead-1 RMS",
        "sec_metric_unit": "mV",
        "mag_cols": [11, 12, 13, 20, 21, 22],
    },
    "pamap2": {
        "display_name": "PAMAP2 Protocol",
        "csv_name": "PAMAP2_Protocol",
        "hz": PAMAP2_SAMPLING_HZ,
        "window_size": PAMAP2_WINDOW_SIZE,
        "step_size": PAMAP2_STEP_SIZE,
        "step_sec": PAMAP2_STEP_SIZE / float(PAMAP2_SAMPLING_HZ),
        "channel_names": list(PAMAP2_28CH_NAMES),
        "class_names": dict(PAMAP2_CLASS_NAMES),
        "acc_cols": [10, 11, 12],       # chest_acc16g_x, chest_acc16g_y, chest_acc16g_z (m/s^2)
        "acc_to_ms2": 1.0,
        "acc_label": "Chest Acc 16g (m/s^2)",
        "sec_cols": [0, 13, 14, 15],    # heart_rate (bpm) + chest_gyro_x/y/z (rad/s)
        "sec_label": "Heart Rate (bpm) & Chest Gyro (rad/s)",
        "sec_metric_name": "Heart Rate Mean",
        "sec_metric_unit": "bpm",
        "mag_cols": [7, 8, 9, 16, 17, 18, 25, 26, 27],
    },
}

OHS_RECOMMENDED_ACTIONS: Dict[int, str] = {
    0: "Nominal posture/motion. Continue standard work-cycle cadence.",
    1: "Moderate biomechanical load. Schedule micro-recovery rotation within 20 min.",
    2: "HIGH ERGONOMIC RISK. Intervene immediately: reduce torso/knee strain or deploy lift assist.",
}


@dataclass
class ReplayDataset:
    """Unscaled held-out or uploaded stream windows aligned for telemetry & multi-model inference."""

    dataset_key: str
    display_name: str
    X_raw: np.ndarray
    y_true: Optional[np.ndarray]
    subjects: np.ndarray
    channel_names: List[str]
    class_names: Dict[int, str]
    hz: int
    window_size: int
    step_size: int
    subject_ids: List[int]
    source_label: str


@dataclass
class LoadedModelBundle:
    """Loaded PyTorch or Classical ML checkpoint with its exact training-fit scaler(s)."""

    family: str            # "dl" or "classical"
    model_name: str
    variant_label: str
    dataset_key: str
    scaler_type: str
    in_channels: int
    include_hr: bool
    num_params: int
    model_size_kb: float
    val_macro_f1: float
    model: Any
    signal_scaler: ChannelScaler
    feat_scaler: Optional[ChannelScaler]
    class_names: Dict[int, str]


@dataclass
class InferenceResult:
    """Single-window prediction, probability distribution, REBA tier, and measured latency."""

    pred_class: int
    pred_label: str
    probs: np.ndarray
    confidence: float
    reba_score: int
    risk_tier: int
    risk_tier_name: str
    e2e_ms: float
    pred_ms: float
    model_label: str
    num_params: int
    model_size_kb: float
    in_channels: int


def _compute_pamap2_train_hr_median() -> float:
    """Compute exact train active heart-rate median without loading full IMU columns."""
    protocol_dir = PAMAP2_DIR / "Protocol"
    valid_labels = set(PAMAP2_RAW_CLASS_IDS)
    hr_samples: List[np.ndarray] = []
    for sid in PAMAP2_TRAIN_SUBJECTS:
        fpath = protocol_dir / f"subject{sid}.dat"
        df = pd.read_csv(fpath, sep=r"\s+", header=None, usecols=[PAMAP2_ACTIVITY_COL, PAMAP2_HR_COL])
        lbl = df[PAMAP2_ACTIVITY_COL].to_numpy(dtype=np.int64)
        hr = df[PAMAP2_HR_COL].to_numpy(dtype=np.float32)
        mask = np.isin(lbl, list(valid_labels)) & np.isfinite(hr)
        if mask.any():
            hr_samples.append(hr[mask])
    if not hr_samples:
        return 95.0
    return float(np.median(np.concatenate(hr_samples)))


def load_test_replay(dataset_key: str) -> ReplayDataset:
    """Load strictly held-out test subjects in unscaled physical units (float32)."""
    if dataset_key not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset_key '{dataset_key}'.")

    spec = DATASET_SPECS[dataset_key]

    if dataset_key == "uci_har":
        label_to_idx = {rid: idx for idx, rid in enumerate(UCI_HAR_RAW_CLASS_IDS)}
        X_raw, y_te, subj_te, _ = _load_raw_split(
            UCI_HAR_DIR, "test", include_tabular=False, label_to_idx=label_to_idx
        )
    elif dataset_key == "mhealth":
        label_to_idx = {rid: idx for idx, rid in enumerate(MHEALTH_RAW_CLASS_IDS)}
        split, _ = _build_mhealth_split(
            MHEALTH_DIR,
            MHEALTH_TEST_SUBJECTS,
            MHEALTH_WINDOW_SIZE,
            MHEALTH_STEP_SIZE,
            label_to_idx,
        )
        X_raw, y_te, subj_te = split.X, split.y, split.subjects
    else:
        protocol_dir = PAMAP2_DIR / "Protocol"
        label_to_idx = {rid: idx for idx, rid in enumerate(PAMAP2_RAW_CLASS_IDS)}
        valid_labels = set(label_to_idx.keys())
        train_hr_median = _compute_pamap2_train_hr_median()
        test_blocks = []
        for sid in PAMAP2_TEST_SUBJECTS:
            blocks, _, _ = _extract_subject_blocks(
                protocol_dir,
                sid,
                include_heart_rate=True,
                max_imu_interp_gap=PAMAP2_MAX_IMU_INTERP_GAP,
                valid_labels=valid_labels,
            )
            test_blocks.extend(blocks)
        split, _ = _windows_from_blocks(
            test_blocks,
            window_size=PAMAP2_WINDOW_SIZE,
            step_size=PAMAP2_STEP_SIZE,
            label_to_idx=label_to_idx,
            include_heart_rate=True,
            train_hr_median=train_hr_median,
        )
        X_raw, y_te, subj_te = split.X, split.y, split.subjects

    return ReplayDataset(
        dataset_key=dataset_key,
        display_name=str(spec["display_name"]),
        X_raw=np.ascontiguousarray(X_raw, dtype=np.float32),
        y_true=np.ascontiguousarray(y_te, dtype=np.int64),
        subjects=np.ascontiguousarray(subj_te, dtype=np.int64),
        channel_names=list(spec["channel_names"]),
        class_names=dict(spec["class_names"]),
        hz=int(spec["hz"]),
        window_size=int(spec["window_size"]),
        step_size=int(spec["step_size"]),
        subject_ids=sorted(np.unique(subj_te).astype(int).tolist()),
        source_label="Held-Out Test Replay",
    )


def _slice_sliding_array(arr: np.ndarray, window_size: int, step_size: int) -> np.ndarray:
    wins, _ = slice_pure_windows_from_block(arr.astype(np.float32, copy=False), window_size, step_size)
    if not wins:
        raise ValueError(
            f"Stream length {len(arr)} rows is shorter than one window ({window_size} samples)."
        )
    return np.stack(wins, axis=0).astype(np.float32, copy=False)


def _read_tabular_stream(file_bytes: bytes, filename: str) -> pd.DataFrame:
    text = file_bytes.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    sep = "," if "," in lines[0] else r"\s+"
    first_tokens = lines[0].split(",") if sep == "," else lines[0].split()
    has_header = False
    for tok in first_tokens:
        try:
            float(tok)
        except ValueError:
            has_header = True
            break

    return pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=0 if has_header else None)


def parse_uploaded_stream(
    file_bytes: bytes,
    filename: str,
    dataset_key: str,
) -> ReplayDataset:
    """Parse user-uploaded CSV/LOG/DAT sensor stream into unscaled windows matching dataset schema."""
    if dataset_key not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset_key '{dataset_key}'.")

    spec = DATASET_SPECS[dataset_key]
    win_sz = int(spec["window_size"])
    step_sz = int(spec["step_size"])
    df = _read_tabular_stream(file_bytes, filename)
    n_cols = df.shape[1]
    y_true: Optional[np.ndarray] = None

    if dataset_key == "mhealth" and n_cols == 24:
        signals = df.iloc[:, :23].to_numpy(dtype=np.float32)
        raw_labels = df.iloc[:, 23].to_numpy(dtype=np.int64)
        label_to_idx = {rid: idx for idx, rid in enumerate(MHEALTH_RAW_CLASS_IDS)}
        blocks = extract_pure_contiguous_blocks(
            raw_labels, exclude_label=0, valid_labels=set(label_to_idx.keys())
        )
        if blocks:
            wins_list: List[np.ndarray] = []
            lbls_list: List[int] = []
            for s, e, raw_lbl in blocks:
                blk_wins, _ = slice_pure_windows_from_block(signals[s:e], win_sz, step_sz)
                for w in blk_wins:
                    wins_list.append(w)
                    lbls_list.append(label_to_idx[raw_lbl])
            if wins_list:
                X_raw = np.stack(wins_list, axis=0).astype(np.float32, copy=False)
                y_true = np.asarray(lbls_list, dtype=np.int64)
            else:
                X_raw = _slice_sliding_array(signals, win_sz, step_sz)
        else:
            X_raw = _slice_sliding_array(signals, win_sz, step_sz)
    elif dataset_key == "pamap2" and n_cols == 54:
        timestamps = df.iloc[:, PAMAP2_TIMESTAMP_COL].to_numpy(dtype=np.float64)
        raw_labels = df.iloc[:, PAMAP2_ACTIVITY_COL].to_numpy(dtype=np.int64)
        hr_series = pd.Series(df.iloc[:, PAMAP2_HR_COL].to_numpy(dtype=np.float32))
        hr_filled = hr_series.ffill().fillna(95.0).to_numpy(dtype=np.float32)[:, None]
        imu = df.iloc[:, PAMAP2_IMU_COL_INDICES].to_numpy(dtype=np.float32)
        imu = _interpolate_imu_block(imu, max_gap=PAMAP2_MAX_IMU_INTERP_GAP)
        full_sig = np.concatenate([hr_filled, imu], axis=1)

        label_to_idx = {rid: idx for idx, rid in enumerate(PAMAP2_RAW_CLASS_IDS)}
        blocks = extract_pure_contiguous_blocks(
            raw_labels,
            exclude_label=0,
            valid_labels=set(label_to_idx.keys()),
            timestamps=timestamps,
            max_dt=0.05,
        )
        if blocks:
            wins_list = []
            lbls_list = []
            for s, e, raw_lbl in blocks:
                blk_wins, _ = slice_pure_windows_from_block(full_sig[s:e], win_sz, step_sz)
                for w in blk_wins:
                    wins_list.append(w)
                    lbls_list.append(label_to_idx[raw_lbl])
            if wins_list:
                X_raw = np.stack(wins_list, axis=0).astype(np.float32, copy=False)
                y_true = np.asarray(lbls_list, dtype=np.int64)
            else:
                X_raw = _slice_sliding_array(full_sig, win_sz, step_sz)
        else:
            X_raw = _slice_sliding_array(full_sig, win_sz, step_sz)
    elif dataset_key == "pamap2" and n_cols == 27:
        imu = _interpolate_imu_block(df.to_numpy(dtype=np.float32), max_gap=PAMAP2_MAX_IMU_INTERP_GAP)
        neutral_hr = np.full((len(imu), 1), 85.0, dtype=np.float32)
        X_raw = _slice_sliding_array(np.concatenate([neutral_hr, imu], axis=1), win_sz, step_sz)
    else:
        expected = len(spec["channel_names"])
        if n_cols != expected:
            raise ValueError(
                f"Expected {expected} signal columns for {spec['display_name']} "
                f"(or native .log/.dat raw format), got {n_cols} columns in '{filename}'."
            )
        X_raw = _slice_sliding_array(df.to_numpy(dtype=np.float32), win_sz, step_sz)

    subjects = np.full(len(X_raw), 999, dtype=np.int64)
    return ReplayDataset(
        dataset_key=dataset_key,
        display_name=str(spec["display_name"]),
        X_raw=X_raw,
        y_true=y_true,
        subjects=subjects,
        channel_names=list(spec["channel_names"]),
        class_names=dict(spec["class_names"]),
        hz=int(spec["hz"]),
        window_size=win_sz,
        step_size=step_sz,
        subject_ids=[999],
        source_label=f"Uploaded Stream ({filename})",
    )


def _scaler_from_ckpt(ckpt: Dict[str, Any]) -> ChannelScaler:
    sc = ChannelScaler(scaler_type=str(ckpt["scaler_type"]))
    sc.center_ = np.asarray(ckpt["scaler_center"], dtype=np.float32)
    sc.scale_ = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    return sc


def _load_pt_bundle(path: Path, dataset_key: str, variant_label: str) -> LoadedModelBundle:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = HybridCNNCfC(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    num_params = int(sum(p.numel() for p in model.parameters()))
    size_kb = round(float(os.path.getsize(path) / 1024.0), 2)
    return LoadedModelBundle(
        family="dl",
        model_name=str(ckpt["model_name"]),
        variant_label=variant_label,
        dataset_key=dataset_key,
        scaler_type=str(ckpt["scaler_type"]),
        in_channels=int(ckpt["model_kwargs"]["in_channels"]),
        include_hr=bool(ckpt.get("include_hr", False)),
        num_params=num_params,
        model_size_kb=size_kb,
        val_macro_f1=float(ckpt["val_macro_f1"]),
        model=model,
        signal_scaler=_scaler_from_ckpt(ckpt),
        feat_scaler=None,
        class_names=dict(ckpt["class_names"]),
    )


def _load_classical_bundle(path: Path, dataset_key: str) -> LoadedModelBundle:
    obj = joblib.load(path)
    clf = obj["model"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    if hasattr(clf, "estimators_"):
        num_params = int(sum(est.tree_.node_count for est in clf.estimators_))
    elif hasattr(clf, "_predictors"):
        num_params = int(sum(pred.nodes.size for row in clf._predictors for pred in row))
    else:
        num_params = 0
    size_kb = round(float(os.path.getsize(path) / 1024.0), 2)
    n_ch = len(obj["channel_names"])
    inc_hr = bool(obj.get("include_hr", False))
    tag = f"{obj['model_name']} ({n_ch}ch{' +HR' if inc_hr else ''}, {obj['scaler_type']})"
    return LoadedModelBundle(
        family="classical",
        model_name=str(obj["model_name"]),
        variant_label=tag,
        dataset_key=dataset_key,
        scaler_type=str(obj["scaler_type"]),
        in_channels=n_ch,
        include_hr=inc_hr,
        num_params=num_params,
        model_size_kb=size_kb,
        val_macro_f1=float(obj["val_macro_f1"]),
        model=clf,
        signal_scaler=obj["signal_scaler"],
        feat_scaler=obj["feat_scaler"],
        class_names=dict(obj["class_names"]),
    )


def load_engine_models(
    dataset_key: str,
    pamap2_dl_variant: str = "28ch_hr",
) -> Dict[str, LoadedModelBundle]:
    """Load saved HybridCNNCfC (Edge DL) and Best Classical ML bundles for a dataset."""
    ds_dir = MODELS_DIR / dataset_key
    if dataset_key == "uci_har":
        dl_bundle = _load_pt_bundle(
            ds_dir / "best_hybrid_cnn_cfc.pt",
            dataset_key,
            "HybridCNNCfC (9ch, standard)",
        )
        cl_bundle = _load_classical_bundle(ds_dir / "best_classical_extracted.joblib", dataset_key)
    elif dataset_key == "mhealth":
        dl_bundle = _load_pt_bundle(
            ds_dir / "best_hybrid_cnn_cfc.pt",
            dataset_key,
            "HybridCNNCfC (23ch, robust)",
        )
        cl_bundle = _load_classical_bundle(ds_dir / "best_classical_extracted.joblib", dataset_key)
    elif dataset_key == "pamap2":
        if pamap2_dl_variant == "27ch_imu":
            dl_bundle = _load_pt_bundle(
                ds_dir / "best_hybrid_cnn_cfc.pt",
                dataset_key,
                "HybridCNNCfC (27ch IMU, sqrt_inv)",
            )
        else:
            dl_bundle = _load_pt_bundle(
                ds_dir / "best_hybrid_cnn_cfc_hr.pt",
                dataset_key,
                "HybridCNNCfC (28ch +HR, standard)",
            )
        cl_bundle = _load_classical_bundle(ds_dir / "best_classical_extracted.joblib", dataset_key)
    else:
        raise ValueError(f"Unsupported dataset_key '{dataset_key}'.")

    return {"dl": dl_bundle, "classical": cl_bundle}


def _slice_model_input(X_win_raw: np.ndarray, bundle: LoadedModelBundle, dataset_key: str) -> np.ndarray:
    """Adapt 28ch (+HR) physical window to 27ch IMU model when inspecting PAMAP2 27ch variant."""
    if X_win_raw.ndim == 2:
        X_batch = X_win_raw[None, :, :]
    else:
        X_batch = X_win_raw
    if dataset_key == "pamap2" and bundle.in_channels == 27 and X_batch.shape[-1] == 28:
        X_batch = X_batch[:, :, 1:]
    if X_batch.shape[-1] != bundle.in_channels:
        raise ValueError(
            f"Channel count mismatch for {bundle.variant_label}: expected {bundle.in_channels}, got {X_batch.shape[-1]}."
        )
    return np.ascontiguousarray(X_batch, dtype=np.float32)


def _probs_from_classical(model: Any, feat_scaled: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(feat_scaled)[0], dtype=np.float64)
    scores = np.asarray(model.decision_function(feat_scaled)[0], dtype=np.float64)
    shifted = scores - np.max(scores)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def infer_single_window(
    bundle: LoadedModelBundle,
    X_win_raw: np.ndarray,
    dataset_key: str,
) -> InferenceResult:
    """Run single-window end-to-end inference under single-thread CPU pinning and measure latency."""
    X_in = _slice_model_input(X_win_raw, bundle, dataset_key)
    prev_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            if bundle.family == "dl":
                with torch.inference_mode():
                    t0 = time.perf_counter()
                    x_sc = bundle.signal_scaler.transform(X_in)
                    t_tensor = torch.from_numpy(x_sc)
                    t1 = time.perf_counter()
                    logits = bundle.model(t_tensor)
                    probs_t = torch.softmax(logits, dim=-1)
                    t2 = time.perf_counter()
                probs = probs_t.squeeze(0).cpu().numpy().astype(np.float64)
            else:
                if hasattr(bundle.model, "n_jobs"):
                    bundle.model.n_jobs = 1
                assert bundle.feat_scaler is not None
                t0 = time.perf_counter()
                x_sc = bundle.signal_scaler.transform(X_in)
                feats = extract_window_features(x_sc)
                feats_sc = bundle.feat_scaler.transform(feats)
                t1 = time.perf_counter()
                probs = _probs_from_classical(bundle.model, feats_sc)
                t2 = time.perf_counter()
    finally:
        torch.set_num_threads(prev_threads)

    e2e_ms = max(0.001, (t2 - t0) * 1000.0)
    pred_ms = min(e2e_ms, max(0.001, (t2 - t1) * 1000.0))

    probs = probs / np.maximum(np.sum(probs), 1e-12)
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])
    pred_label = bundle.class_names.get(pred_class, f"Class {pred_class}")

    tier, reba_score = RISK_MAP[dataset_key][pred_class]
    tier_name = RISK_TIER_NAMES[tier]

    return InferenceResult(
        pred_class=pred_class,
        pred_label=pred_label,
        probs=probs,
        confidence=confidence,
        reba_score=int(reba_score),
        risk_tier=int(tier),
        risk_tier_name=tier_name,
        e2e_ms=float(e2e_ms),
        pred_ms=float(pred_ms),
        model_label=bundle.variant_label,
        num_params=bundle.num_params,
        model_size_kb=bundle.model_size_kb,
        in_channels=bundle.in_channels,
    )


def evaluate_subject_batch(
    bundle: LoadedModelBundle,
    X_subject_raw: np.ndarray,
    dataset_key: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized fast batch evaluation across one held-out subject stream for shift REBA ledger."""
    X_in = _slice_model_input(X_subject_raw, bundle, dataset_key)
    if bundle.family == "dl":
        x_sc = bundle.signal_scaler.transform(X_in)
        preds_list: List[np.ndarray] = []
        confs_list: List[np.ndarray] = []
        bundle.model.eval()
        with torch.inference_mode():
            for s in range(0, len(x_sc), 256):
                logits = bundle.model(torch.from_numpy(x_sc[s : s + 256]))
                p = torch.softmax(logits, dim=-1).cpu().numpy()
                preds_list.append(np.argmax(p, axis=1))
                confs_list.append(np.max(p, axis=1))
        return np.concatenate(preds_list), np.concatenate(confs_list)

    assert bundle.feat_scaler is not None
    x_sc = bundle.signal_scaler.transform(X_in)
    feats = extract_window_features(x_sc)
    feats_sc = bundle.feat_scaler.transform(feats)
    if hasattr(bundle.model, "predict_proba"):
        p = np.asarray(bundle.model.predict_proba(feats_sc), dtype=np.float64)
        return np.argmax(p, axis=1), np.max(p, axis=1)
    scores = np.asarray(bundle.model.decision_function(feats_sc), dtype=np.float64)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    p = np.exp(shifted)
    p /= np.sum(p, axis=1, keepdims=True)
    return np.argmax(p, axis=1), np.max(p, axis=1)


def compute_window_biomechanics(X_win_raw: np.ndarray, dataset_key: str) -> Dict[str, float]:
    """Compute unit-consistent |norm(a) - 9.81| m/s^2 dynamic load and secondary channel telemetry."""
    spec = DATASET_SPECS[dataset_key]
    acc_cols = spec["acc_cols"]
    scale = float(spec["acc_to_ms2"])

    acc_ms2 = X_win_raw[:, acc_cols].astype(np.float64) * scale
    acc_norm = np.sqrt(np.sum(acc_ms2 ** 2, axis=1))
    dyn_load = np.abs(acc_norm - 9.81)

    if dataset_key == "mhealth":
        ecg1 = X_win_raw[:, 3].astype(np.float64)
        ecg1_ac = ecg1 - np.mean(ecg1)
        sec_val = float(np.sqrt(np.mean(ecg1_ac ** 2)))
    elif dataset_key == "pamap2":
        sec_val = float(np.mean(X_win_raw[:, 0].astype(np.float64)))
    else:
        gyro = X_win_raw[:, spec["sec_cols"]].astype(np.float64)
        sec_val = float(np.sqrt(np.mean(np.sum(gyro ** 2, axis=1))))

    return {
        "mean_dyn_load_ms2": float(np.mean(dyn_load)),
        "peak_dyn_load_ms2": float(np.max(dyn_load)),
        "mean_acc_norm_ms2": float(np.mean(acc_norm)),
        "sec_scalar": sec_val,
    }


def apply_perturbations(
    X_win_raw: np.ndarray,
    dataset_key: str,
    gaussian_sigma: float = 0.0,
    dropout_rate: float = 0.0,
    mag_dc_bias: float = 0.0,
    channel_scales: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """Inject realistic sensor noise, packet dropout, and magnetometer DC bias on one physical window."""
    rng = np.random.default_rng(seed)
    X_out = np.array(X_win_raw, dtype=np.float32, copy=True)

    if gaussian_sigma > 0.0:
        if channel_scales is not None and len(channel_scales) == X_out.shape[1]:
            scales = np.asarray(channel_scales, dtype=np.float32)
        else:
            scales = np.maximum(np.std(X_out, axis=0), 1e-2).astype(np.float32)
        noise = rng.normal(0.0, float(gaussian_sigma), size=X_out.shape).astype(np.float32)
        X_out += noise * scales[None, :]

    if dropout_rate > 0.0:
        p_drop = float(np.clip(dropout_rate, 0.0, 0.95))
        keep_mask = rng.random(X_out.shape[0]) >= p_drop
        if not keep_mask.any():
            keep_mask[0] = True
        X_out[~keep_mask, :] = 0.0

    mag_cols = DATASET_SPECS[dataset_key]["mag_cols"]
    if abs(mag_dc_bias) > 0.0 and mag_cols:
        X_out[:, mag_cols] += np.float32(mag_dc_bias)

    return X_out


def get_ohs_action(risk_tier: int, confidence: float, conf_threshold: float, peak_dyn_ms2: float) -> str:
    """Return deterministic ISO/OHS engineering decision action without emojis."""
    if confidence < conf_threshold:
        return (
            f"UNCERTAIN PREDICTION (conf={confidence:.2f} < {conf_threshold:.2f}). "
            "Route window for manual ergonomic safety verification."
        )
    if risk_tier == 2 or peak_dyn_ms2 > 8.0:
        return OHS_RECOMMENDED_ACTIONS[2]
    if risk_tier == 1 or peak_dyn_ms2 > 5.0:
        return OHS_RECOMMENDED_ACTIONS[1]
    return OHS_RECOMMENDED_ACTIONS[0]


def build_shift_ledger_df(
    history_records: List[Dict[str, Any]],
    step_sec: float,
) -> pd.DataFrame:
    """Convert recorded stream steps into a structured shift ergonomic ledger DataFrame."""
    if not history_records:
        return pd.DataFrame(
            columns=[
                "step_idx",
                "window_idx",
                "time_sec",
                "subject",
                "pred_label",
                "true_label",
                "confidence",
                "uncertain",
                "pred_reba",
                "true_reba",
                "risk_tier",
                "risk_tier_name",
                "mean_dyn_ms2",
                "peak_dyn_ms2",
                "e2e_ms",
                "action",
            ]
        )
    df = pd.DataFrame(history_records).sort_values("window_idx").reset_index(drop=True)
    df["step_sec"] = float(step_sec)
    df["cum_pred_reba_min"] = np.cumsum(df["pred_reba"].to_numpy(dtype=np.float64) * (step_sec / 60.0))
    if "true_reba" in df.columns and df["true_reba"].notna().all():
        df["cum_true_reba_min"] = np.cumsum(df["true_reba"].to_numpy(dtype=np.float64) * (step_sec / 60.0))
    else:
        df["cum_true_reba_min"] = np.nan
    return df


def compute_risk_time_summary(ledger_df: pd.DataFrame, step_sec: float) -> pd.DataFrame:
    """Summarize total exposure duration (sec) and share (%) across REBA risk tiers."""
    total_n = max(len(ledger_df), 1)
    rows = []
    for tier_id in (0, 1, 2):
        cnt = int((ledger_df["risk_tier"] == tier_id).sum()) if not ledger_df.empty else 0
        sec = cnt * float(step_sec)
        pct = (cnt / total_n) * 100.0 if not ledger_df.empty else 0.0
        rows.append(
            {
                "risk_tier": tier_id,
                "Risk Tier": RISK_TIER_NAMES[tier_id],
                "Windows": cnt,
                "Duration (s)": round(sec, 2),
                "Share (%)": round(pct, 1),
            }
        )
    return pd.DataFrame(rows)


def extract_incidents_df(ledger_df: pd.DataFrame) -> pd.DataFrame:
    """Filter engineering incident log for High REBA, >5.0 m/s^2 dynamic peaks, or uncertain outputs."""
    if ledger_df.empty:
        return ledger_df.copy()
    mask = (
        (ledger_df["risk_tier"] == 2)
        | (ledger_df["peak_dyn_ms2"] > 5.0)
        | (ledger_df["uncertain"].astype(bool))
    )
    cols = [
        "window_idx",
        "time_sec",
        "pred_label",
        "risk_tier_name",
        "pred_reba",
        "confidence",
        "peak_dyn_ms2",
        "action",
    ]
    return ledger_df.loc[mask, cols].reset_index(drop=True)


def export_audit_csv(ledger_df: pd.DataFrame) -> bytes:
    return ledger_df.to_csv(index=False).encode("utf-8")


def export_audit_json(
    ledger_df: pd.DataFrame,
    meta: Dict[str, Any],
    risk_summary_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
) -> bytes:
    payload = {
        "audit_metadata": meta,
        "risk_tier_summary": risk_summary_df.to_dict(orient="records"),
        "incident_count": int(len(incidents_df)),
        "incidents": incidents_df.to_dict(orient="records"),
        "windows": ledger_df.to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def load_validated_artifacts() -> Dict[str, pd.DataFrame]:
    """Load validated Phase 3-5 CSV artifacts from results/ for Tab 4 audit visualizations."""
    names = {
        "benchmark": "benchmark_summary.csv",
        "shap_groups": "shap_summary_groups.csv",
        "shap_channels": "shap_sensor_importance.csv",
        "xai_pruning": "xai_pruning_ablation.csv",
        "robustness_folds": "robustness_folds_seeds.csv",
        "robustness_stats": "robustness_stats.csv",
        "ergo_summary": "ergonomics_risk_summary.csv",
    }
    out: Dict[str, pd.DataFrame] = {}
    for k, fname in names.items():
        p = RESULTS_DIR / fname
        out[k] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return out
