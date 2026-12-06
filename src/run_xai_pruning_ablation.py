"""Phase 5 XAI-guided magnetometer pruning ablation across mHealth and PAMAP2."""

from __future__ import annotations

import gc
import time
from typing import Any, Dict, List, Tuple

from src.config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR, configure_runtime

configure_runtime()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from src.data import (
    ChannelScaler,
    DatasetBundle,
    SplitData,
    compute_class_weights,
    load_mhealth,
    load_pamap2,
    to_sklearn_class_weight,
)
from src.features import extract_window_features
from src.models import HybridCNNCfC, build_classical_model, classical_model_size_kb, count_classical_params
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

PRUNING_CSV = RESULTS_DIR / "xai_pruning_ablation.csv"
FIGURES_DIR = RESULTS_DIR / "figures"


def _slice_bundle_channels(bundle: DatasetBundle, keep_indices: List[int], tag: str) -> DatasetBundle:
    idx = np.asarray(keep_indices, dtype=np.int64)
    sliced_scaler = ChannelScaler(scaler_type=bundle.scaler_type)
    sliced_scaler.center_ = bundle.scaler.center_[idx].copy()
    sliced_scaler.scale_ = bundle.scaler.scale_[idx].copy()

    def _slice_split(sp: SplitData) -> SplitData:
        return SplitData(
            X=np.ascontiguousarray(sp.X[:, :, idx], dtype=np.float32),
            y=sp.y.copy(),
            subjects=sp.subjects.copy(),
            is_pure_window=sp.is_pure_window.copy(),
            X_tabular=None,
        )

    return DatasetBundle(
        name=bundle.name,
        train=_slice_split(bundle.train),
        val=_slice_split(bundle.val),
        test=_slice_split(bundle.test),
        channel_names=[bundle.channel_names[i] for i in keep_indices],
        class_names=dict(bundle.class_names),
        raw_class_ids=list(bundle.raw_class_ids),
        sampling_hz=bundle.sampling_hz,
        window_size=bundle.window_size,
        step_size=bundle.step_size,
        scaler_type=bundle.scaler_type,
        scaler=sliced_scaler,
        tabular_scaler=None,
        metadata={**bundle.metadata, "pruning_tag": tag},
    )


def _unscale_pool(bundle: DatasetBundle, max_n: int = 300) -> np.ndarray:
    sub = bundle.test.X[:max_n]
    return np.ascontiguousarray(sub * bundle.scaler.scale_ + bundle.scaler.center_, dtype=np.float32)


def _eval_classical(
    bundle: DatasetBundle,
    model_name: str,
    channel_config: str,
    pruned_mag: bool,
    include_hr: bool,
    weight_strategy: str = "effective_number",
) -> Dict[str, Any]:
    F_tr = extract_window_features(bundle.train.X)
    F_va = extract_window_features(bundle.val.X)
    F_te = extract_window_features(bundle.test.X)
    feat_scaler = ChannelScaler(scaler_type=bundle.scaler_type).fit(F_tr)
    F_tr = feat_scaler.transform(F_tr, inplace=True)
    F_va = feat_scaler.transform(F_va, inplace=True)
    F_te = feat_scaler.transform(F_te, inplace=True)

    cw = to_sklearn_class_weight(
        compute_class_weights(bundle.train.y, bundle.num_classes, strategy=weight_strategy, beta=0.999)
    )
    clf = build_classical_model(model_name, class_weight_dict=cw, seed=RANDOM_SEED)
    t0 = time.perf_counter()
    clf.fit(F_tr, bundle.train.y)
    train_sec = float(time.perf_counter() - t0)

    va_pred = clf.predict(F_va)
    va_sum, _, _ = compute_classification_metrics(bundle.val.y, va_pred, bundle.class_names)
    te_pred = clf.predict(F_te)
    te_sum, _, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)

    lat = measure_classical_latency(
        clf,
        signal_scaler=bundle.scaler,
        feat_scaler=feat_scaler,
        X_raw_pool=_unscale_pool(bundle),
        use_extractor=True,
    )
    row = {
        "dataset": bundle.name,
        "model": model_name,
        "scaler": bundle.scaler_type,
        "include_hr": bool(include_hr),
        "pruned_magnetometer": bool(pruned_mag),
        "channel_config": channel_config,
        "n_channels": len(bundle.channel_names),
        "weight_strategy": weight_strategy,
        "val_macro_f1": round(va_sum["macro_f1"], 6),
        "accuracy": round(te_sum["accuracy"], 6),
        "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
        "macro_f1": round(te_sum["macro_f1"], 6),
        "min_class_recall": round(te_sum["min_class_recall"], 6),
        "min_class_name": te_sum["min_class_name"],
        "latency_e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
        "latency_pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
        "num_params": count_classical_params(clf),
        "model_size_kb": round(classical_model_size_kb(clf), 2),
        "train_time_sec": round(train_sec, 2),
    }
    print(
        f"  [{bundle.name:15s}] {model_name:14s} | {channel_config:26s} | testMacroF1={row['macro_f1']:.4f} "
        f"| balAcc={row['balanced_accuracy']:.4f} | minRec={row['min_class_recall']:.4f} | e2e={row['latency_e2e_p50_ms']:.3f}ms"
    )
    return row


def _eval_ncp(
    bundle: DatasetBundle,
    channel_config: str,
    pruned_mag: bool,
    include_hr: bool,
    epochs: int,
    batch_size: int,
    patience: int,
    weight_strategy: str = "effective_number",
    save_path: str | None = None,
) -> Dict[str, Any]:
    set_seed(RANDOM_SEED, num_threads=4)
    kwargs = {
        "in_channels": len(bundle.channel_names),
        "num_classes": bundle.num_classes,
        "cfc_units": 48,
        "cfc_out": 24,
        "dropout": 0.2,
        "seed": RANDOM_SEED,
    }
    model = HybridCNNCfC(**kwargs)
    print(f"  -> Training HybridCNNCfC | {bundle.name} | {channel_config} | scaler={bundle.scaler_type}")
    model, tr_info = train_torch_model(
        model=model,
        train_split=bundle.train,
        val_split=bundle.val,
        num_classes=bundle.num_classes,
        weight_strategy=weight_strategy,
        epochs=epochs,
        batch_size=batch_size,
        lr=2e-3,
        weight_decay=1e-4,
        patience=patience,
        seed=RANDOM_SEED,
    )
    te_pred = predict_torch(model, bundle.test.X, batch_size=256)
    te_sum, _, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)
    lat = measure_torch_latency(model, bundle.scaler, _unscale_pool(bundle))

    if save_path is not None:
        p = MODELS_DIR / save_path
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_name": "HybridCNNCfC",
                "model_class": "HybridCNNCfC",
                "model_kwargs": kwargs,
                "scaler_type": bundle.scaler_type,
                "scaler_center": bundle.scaler.center_,
                "scaler_scale": bundle.scaler.scale_,
                "include_hr": bool(include_hr),
                "weight_strategy": weight_strategy,
                "channel_names": bundle.channel_names,
                "class_names": bundle.class_names,
                "val_macro_f1": tr_info["best_val_macro_f1"],
                "test_metrics": te_sum,
            },
            p,
        )
        print(f"  Saved checkpoint -> {p}")

    row = {
        "dataset": bundle.name,
        "model": "HybridCNNCfC",
        "scaler": bundle.scaler_type,
        "include_hr": bool(include_hr),
        "pruned_magnetometer": bool(pruned_mag),
        "channel_config": channel_config,
        "n_channels": len(bundle.channel_names),
        "weight_strategy": weight_strategy,
        "val_macro_f1": round(tr_info["best_val_macro_f1"], 6),
        "accuracy": round(te_sum["accuracy"], 6),
        "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
        "macro_f1": round(te_sum["macro_f1"], 6),
        "min_class_recall": round(te_sum["min_class_recall"], 6),
        "min_class_name": te_sum["min_class_name"],
        "latency_e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
        "latency_pred_p50_ms": round(lat["latency_pred_p50_ms"], 4),
        "num_params": count_torch_params(model),
        "model_size_kb": round(torch_model_size_kb(model), 2),
        "train_time_sec": round(tr_info["train_time_sec"], 2),
    }
    print(
        f"  [{bundle.name:15s}] HybridCNNCfC   | {channel_config:26s} | testMacroF1={row['macro_f1']:.4f} "
        f"| balAcc={row['balanced_accuracy']:.4f} | minRec={row['min_class_recall']:.4f} | e2e={row['latency_e2e_p50_ms']:.3f}ms"
    )
    return row


def _plot_pruning(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["Setting"] = np.where(df["pruned_magnetometer"], "No Magnetometer", "Full Channels")
    df["PanelGroup"] = (
        df["dataset"].str.replace("_Protocol", "")
        + np.where(df["include_hr"], " (+HR)", "")
        + "\n"
        + df["model"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))
    for ax, (metric, title, ylabel) in zip(
        axes,
        [
            ("macro_f1", "XAI-Guided Magnetometer Pruning: Test Macro-F1", "Test Macro-F1"),
            ("min_class_recall", "XAI-Guided Magnetometer Pruning: Worst-Class Recall", "Min-Class Recall"),
        ],
    ):
        sns.barplot(
            data=df,
            x="PanelGroup",
            y=metric,
            hue="Setting",
            hue_order=["Full Channels", "No Magnetometer"],
            ax=ax,
            palette=["#2b6cb0", "#e07a5f"],
        )
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.08)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        for p in ax.patches:
            h = p.get_height()
            if h > 0.01:
                ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h + 0.012), ha="center", va="bottom", fontsize=7.8)

    fig.suptitle(
        "Empirical Validation of SHAP Magnetometer Attribution (Full vs Pruned Magnetometer Channels)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = FIGURES_DIR / "ablation_xai_magnetometer_pruning.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def main() -> None:
    configure_runtime()
    set_seed(RANDOM_SEED, num_threads=4)
    rows: List[Dict[str, Any]] = []

    print("\n" + "=" * 92)
    print("PHASE 5: XAI-GUIDED MAGNETOMETER PRUNING ABLATION")
    print("=" * 92)

    # 1. mHealth: ExtraTrees (standard) & HybridCNNCfC (robust), 23ch vs 17ch (no mag)
    mh_std = load_mhealth(scaler_type="standard")
    keep_mh = [i for i, c in enumerate(mh_std.channel_names) if "_mag_" not in c]
    assert len(keep_mh) == 17
    mh_std_nomag = _slice_bundle_channels(mh_std, keep_mh, "17ch_no_mag")
    rows.append(_eval_classical(mh_std, "ExtraTrees", "23ch (Full)", False, False))
    rows.append(_eval_classical(mh_std_nomag, "ExtraTrees", "17ch (No Mag)", True, False))
    del mh_std, mh_std_nomag
    gc.collect()

    mh_rob = load_mhealth(scaler_type="robust")
    mh_rob_nomag = _slice_bundle_channels(mh_rob, keep_mh, "17ch_no_mag")
    rows.append(_eval_ncp(mh_rob, "23ch (Full)", False, False, epochs=30, batch_size=128, patience=7))
    rows.append(_eval_ncp(mh_rob_nomag, "17ch (No Mag)", True, False, epochs=30, batch_size=128, patience=7))
    del mh_rob, mh_rob_nomag
    gc.collect()

    # 2. PAMAP2 27 IMU: RandomForest & HybridCNNCfC (standard), 27ch vs 18ch (no mag)
    p2_27 = load_pamap2(scaler_type="standard", include_heart_rate=False)
    keep_p2_27 = [i for i, c in enumerate(p2_27.channel_names) if "_mag_" not in c]
    assert len(keep_p2_27) == 18
    p2_18 = _slice_bundle_channels(p2_27, keep_p2_27, "18ch_no_mag")
    rows.append(_eval_classical(p2_27, "RandomForest", "27ch (IMU Full)", False, False))
    rows.append(_eval_classical(p2_18, "RandomForest", "18ch (IMU No Mag)", True, False))
    rows.append(_eval_ncp(p2_27, "27ch (IMU Full)", False, False, epochs=25, batch_size=256, patience=6))
    rows.append(_eval_ncp(p2_18, "18ch (IMU No Mag)", True, False, epochs=25, batch_size=256, patience=6))
    del p2_27, p2_18
    gc.collect()

    # 3. PAMAP2 28 (+HR): RandomForest & HybridCNNCfC (standard), 28ch vs 19ch (no mag)
    p2_28 = load_pamap2(scaler_type="standard", include_heart_rate=True)
    keep_p2_28 = [i for i, c in enumerate(p2_28.channel_names) if "_mag_" not in c]
    assert len(keep_p2_28) == 19
    p2_19 = _slice_bundle_channels(p2_28, keep_p2_28, "19ch_hr_no_mag")
    rows.append(_eval_classical(p2_28, "RandomForest", "28ch (IMU+HR Full)", False, True))
    rows.append(_eval_classical(p2_19, "RandomForest", "19ch (IMU+HR No Mag)", True, True))
    rows.append(
        _eval_ncp(
            p2_28,
            "28ch (IMU+HR Full)",
            False,
            True,
            epochs=25,
            batch_size=256,
            patience=6,
            save_path="pamap2/best_hybrid_cnn_cfc_hr.pt",
        )
    )
    rows.append(_eval_ncp(p2_19, "19ch (IMU+HR No Mag)", True, True, epochs=25, batch_size=256, patience=6))
    del p2_28, p2_19
    gc.collect()

    df = pd.DataFrame(rows)
    base_map = {
        (r.dataset, r.model, bool(r.include_hr)): r.macro_f1
        for r in df[~df["pruned_magnetometer"]].itertuples(index=False)
    }
    df["delta_macro_f1_vs_full"] = [
        round(float(r.macro_f1 - base_map[(r.dataset, r.model, bool(r.include_hr))]), 6)
        for r in df.itertuples(index=False)
    ]
    df.to_csv(PRUNING_CSV, index=False)
    print(f"\nSaved {PRUNING_CSV} ({len(df)} rows)")
    print(df[["dataset", "model", "channel_config", "macro_f1", "delta_macro_f1_vs_full", "min_class_recall", "latency_e2e_p50_ms"]].to_string(index=False))

    _plot_pruning(df)
    plt.close("all")


if __name__ == "__main__":
    main()
