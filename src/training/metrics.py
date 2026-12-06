"""Classification metrics, parameter/disk footprint, and honest batch_size=1 latency measurement."""

from __future__ import annotations

import io
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.features.tabular import extract_window_features


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Dict[int, str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray]:
    """Compute macro/balanced classification metrics and per-class recall/F1."""
    k = len(class_names)
    labels = list(range(k))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    min_idx = int(np.argmin(rec))
    summary = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "min_class_recall": float(rec[min_idx]),
        "min_class_name": class_names[min_idx],
    }

    per_class: List[Dict[str, Any]] = []
    for i in labels:
        per_class.append(
            {
                "class_idx": i,
                "class_name": class_names[i],
                "support": int(supp[i]),
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
            }
        )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return summary, per_class, cm


def count_torch_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def torch_model_size_kb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return float(buf.tell() / 1024.0)


from threadpoolctl import threadpool_limits


def measure_torch_latency(
    model: torch.nn.Module,
    signal_scaler,
    X_raw_pool: np.ndarray,
    warmup: int = 50,
    n_runs: int = 300,
) -> Dict[str, float]:
    """Measure batch_size=1 p50/p95 latency (ms) in a single loop under single-thread CPU pinning.

    Recording t0 -> preprocess -> t1 -> predict -> t2 inside the same iteration mathematically
    guarantees pred <= e2e without cross-loop CPU scheduling drift.
    """
    model.eval()
    n_pool = len(X_raw_pool)
    e2e_times: List[float] = []
    pred_times: List[float] = []
    prev_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            with torch.inference_mode():
                for i in range(warmup):
                    x1_raw = X_raw_pool[i % n_pool : (i % n_pool) + 1]
                    x1_scaled = signal_scaler.transform(x1_raw)
                    _ = model(torch.from_numpy(x1_scaled))

                for i in range(n_runs):
                    x1_raw = X_raw_pool[i % n_pool : (i % n_pool) + 1]
                    t0 = time.perf_counter()
                    x1_scaled = signal_scaler.transform(x1_raw)
                    t_in = torch.from_numpy(x1_scaled)
                    t1 = time.perf_counter()
                    _ = model(t_in)
                    t2 = time.perf_counter()
                    pred_times.append((t2 - t1) * 1000.0)
                    e2e_times.append((t2 - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev_threads)

    e2e_p50 = float(np.percentile(e2e_times, 50))
    e2e_p95 = float(np.percentile(e2e_times, 95))
    pred_p50 = float(np.percentile(pred_times, 50))
    pred_p95 = float(np.percentile(pred_times, 95))
    assert pred_p50 <= e2e_p50 and pred_p95 <= e2e_p95, (
        f"Latency invariant violated: pred=({pred_p50:.4f}, {pred_p95:.4f}) > e2e=({e2e_p50:.4f}, {e2e_p95:.4f})"
    )
    return {
        "latency_e2e_p50_ms": e2e_p50,
        "latency_e2e_p95_ms": e2e_p95,
        "latency_pred_p50_ms": pred_p50,
        "latency_pred_p95_ms": pred_p95,
    }


def measure_classical_latency(
    model,
    signal_scaler,
    feat_scaler,
    X_raw_pool: np.ndarray,
    use_extractor: bool = True,
    warmup: int = 50,
    n_runs: int = 300,
) -> Dict[str, float]:
    """Measure batch_size=1 p50/p95 latency (ms) in a single loop under single-thread CPU pinning."""
    prev_n_jobs: Optional[int] = getattr(model, "n_jobs", None)
    if prev_n_jobs is not None:
        model.n_jobs = 1

    n_pool = len(X_raw_pool)
    e2e_times: List[float] = []
    pred_times: List[float] = []

    try:
        with threadpool_limits(limits=1):
            for i in range(warmup):
                x1_raw = X_raw_pool[i % n_pool : (i % n_pool) + 1]
                if use_extractor:
                    w = signal_scaler.transform(x1_raw)
                    f = extract_window_features(w)
                    fs = feat_scaler.transform(f)
                else:
                    fs = feat_scaler.transform(x1_raw)
                _ = model.predict(fs)

            for i in range(n_runs):
                x1_raw = X_raw_pool[i % n_pool : (i % n_pool) + 1]
                t0 = time.perf_counter()
                if use_extractor:
                    w = signal_scaler.transform(x1_raw)
                    f = extract_window_features(w)
                    fs = feat_scaler.transform(f)
                else:
                    fs = feat_scaler.transform(x1_raw)
                t1 = time.perf_counter()
                _ = model.predict(fs)
                t2 = time.perf_counter()
                pred_times.append((t2 - t1) * 1000.0)
                e2e_times.append((t2 - t0) * 1000.0)
    finally:
        if prev_n_jobs is not None:
            model.n_jobs = prev_n_jobs

    e2e_p50 = float(np.percentile(e2e_times, 50))
    e2e_p95 = float(np.percentile(e2e_times, 95))
    pred_p50 = float(np.percentile(pred_times, 50))
    pred_p95 = float(np.percentile(pred_times, 95))
    assert pred_p50 <= e2e_p50 and pred_p95 <= e2e_p95, (
        f"Latency invariant violated: pred=({pred_p50:.4f}, {pred_p95:.4f}) > e2e=({e2e_p50:.4f}, {e2e_p95:.4f})"
    )
    return {
        "latency_e2e_p50_ms": e2e_p50,
        "latency_e2e_p95_ms": e2e_p95,
        "latency_pred_p50_ms": pred_p50,
        "latency_pred_p95_ms": pred_p95,
    }
