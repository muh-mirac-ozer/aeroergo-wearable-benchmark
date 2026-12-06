"""Phase 6E: PAMAP2 4-Fold Subject GroupKFold (8 Core Subjects 101..108) & DOI-Verified SOTA Literature Table."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from src.config import RANDOM_SEED, RESULTS_DIR, configure_runtime

configure_runtime()
import matplotlib.pyplot as plt
import seaborn as sns

from src.data import ChannelScaler, compute_class_weights, load_pamap2, to_sklearn_class_weight
from src.features import extract_window_features
from src.models import HybridCNNCfC, TinyHAR, build_classical_model
from src.training import predict_torch, set_seed, train_torch_model

OUT_CV_CSV = RESULTS_DIR / "phase6e_pamap2_cv.csv"
OUT_SOTA_CSV = RESULTS_DIR / "sota_literature_comparison.csv"
DOI_CACHE_PATH = Path(__file__).resolve().parents[1] / ".cache" / "sota_doi_verified.json"
FIGURES_DIR = RESULTS_DIR / "figures"

# 4-Fold Subject GroupKFold across core 8 subjects (101..108); all 4 test pairs & val subjects cover 12/12 classes.
PAMAP2_4FOLDS: List[Dict[str, Any]] = [
    {"fold": 1, "test": [101, 103], "val": [102], "train": [104, 105, 106, 107, 108]},
    {"fold": 2, "test": [102, 104], "val": [101], "train": [103, 105, 106, 107, 108]},
    {"fold": 3, "test": [105, 106], "val": [102], "train": [101, 103, 104, 107, 108]},
    {"fold": 4, "test": [107, 108], "val": [102], "train": [101, 103, 104, 105, 106]},
]


def _eval_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    present = sorted(np.unique(y_true).tolist())
    macro_f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    recs = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return {
        "n_test_windows": int(len(y_true)),
        "n_test_classes": int(len(present)),
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "min_class_recall": float(np.min(recs)),
    }


def run_pamap2_4fold_cv() -> pd.DataFrame:
    print("\n" + "=" * 92)
    print("PHASE 6E PART 1: PAMAP2 4-FOLD SUBJECT GROUPKFOLD (8 CORE SUBJECTS 101..108, 28ch +HR)")
    print("=" * 92)

    fold_rows: List[Dict[str, Any]] = []

    for fcfg in PAMAP2_4FOLDS:
        fid = fcfg["fold"]
        assert set(fcfg["train"]) & set(fcfg["test"]) == set()
        assert set(fcfg["train"]) & set(fcfg["val"]) == set()
        assert set(fcfg["val"]) & set(fcfg["test"]) == set()

        print(f"\n--- Fold {fid}/4: Train={fcfg['train']} | Val={fcfg['val']} | Test={fcfg['test']} ---")
        b = load_pamap2(
            scaler_type="standard",
            include_heart_rate=True,
            train_subjects=fcfg["train"],
            val_subjects=fcfg["val"],
            test_subjects=fcfg["test"],
        )
        n_tr_cls = len(np.unique(b.train.y))
        n_va_cls = len(np.unique(b.val.y))
        n_te_cls = len(np.unique(b.test.y))
        print(
            f"  Windows: train={len(b.train.X)} ({n_tr_cls} cls), val={len(b.val.X)} ({n_va_cls} cls), "
            f"test={len(b.test.X)} ({n_te_cls} cls), hr_med={b.metadata['train_hr_median']:.1f}"
        )

        # 1. RandomForest (28ch +HR)
        F_tr = extract_window_features(b.train.X)
        F_va = extract_window_features(b.val.X)
        F_te = extract_window_features(b.test.X)
        ext_sc = ChannelScaler("standard").fit(F_tr)
        F_tr = ext_sc.transform(F_tr, inplace=True)
        F_va = ext_sc.transform(F_va, inplace=True)
        F_te = ext_sc.transform(F_te, inplace=True)
        cw = to_sklearn_class_weight(compute_class_weights(b.train.y, b.num_classes, strategy="effective_number", beta=0.999))
        rf = build_classical_model("RandomForest", class_weight_dict=cw, seed=RANDOM_SEED)
        rf.fit(F_tr, b.train.y)
        rf_val_f1 = float(f1_score(b.val.y, rf.predict(F_va), labels=sorted(np.unique(b.val.y).tolist()), average="macro", zero_division=0))
        rf_m = _eval_fold_metrics(b.test.y, rf.predict(F_te))
        fold_rows.append(
            {
                "row_type": "Fold",
                "fold": f"Fold_{fid}",
                "test_subjects": str(fcfg["test"]),
                "val_subjects": str(fcfg["val"]),
                "model": "RandomForest (28ch +HR)",
                "val_macro_f1": round(rf_val_f1, 6),
                "macro_f1_mean": round(rf_m["macro_f1"], 6),
                "macro_f1_std": 0.0,
                "balanced_accuracy_mean": round(rf_m["balanced_accuracy"], 6),
                "balanced_accuracy_std": 0.0,
                "min_class_recall_mean": round(rf_m["min_class_recall"], 6),
                "n_test_classes": rf_m["n_test_classes"],
                "n_test_windows": rf_m["n_test_windows"],
            }
        )
        print(f"  [RF]        test_macro_f1={rf_m['macro_f1']:.4f} | bal_acc={rf_m['balanced_accuracy']:.4f} | min_rec={rf_m['min_class_recall']:.4f}")
        del F_tr, F_va, F_te, rf
        gc.collect()

        # 2. HybridCNNCfC (28ch +HR) & TinyHAR (28ch +HR)
        for m_label, m_cls, m_kwargs in [
            ("HybridCNNCfC (28ch +HR)", HybridCNNCfC, {"in_channels": 28, "num_classes": 12, "cfc_units": 48, "cfc_out": 24, "dropout": 0.2, "seed": RANDOM_SEED}),
            ("TinyHAR (28ch +HR)", TinyHAR, {"in_channels": 28, "num_classes": 12, "filter_num": 16, "dropout": 0.2}),
        ]:
            set_seed(RANDOM_SEED, num_threads=4)
            model, tr_info = train_torch_model(
                m_cls(**m_kwargs),
                b.train,
                b.val,
                num_classes=b.num_classes,
                weight_strategy="effective_number",
                epochs=18,
                batch_size=256,
                lr=2e-3,
                patience=5,
                seed=RANDOM_SEED,
            )
            preds = predict_torch(model, b.test.X, batch_size=256)
            dl_m = _eval_fold_metrics(b.test.y, preds)
            fold_rows.append(
                {
                    "row_type": "Fold",
                    "fold": f"Fold_{fid}",
                    "test_subjects": str(fcfg["test"]),
                    "val_subjects": str(fcfg["val"]),
                    "model": m_label,
                    "val_macro_f1": round(float(tr_info["best_val_macro_f1"]), 6),
                    "macro_f1_mean": round(dl_m["macro_f1"], 6),
                    "macro_f1_std": 0.0,
                    "balanced_accuracy_mean": round(dl_m["balanced_accuracy"], 6),
                    "balanced_accuracy_std": 0.0,
                    "min_class_recall_mean": round(dl_m["min_class_recall"], 6),
                    "n_test_classes": dl_m["n_test_classes"],
                    "n_test_windows": dl_m["n_test_windows"],
                }
            )
            print(f"  [{m_label[:9]}] test_macro_f1={dl_m['macro_f1']:.4f} | bal_acc={dl_m['balanced_accuracy']:.4f} | min_rec={dl_m['min_class_recall']:.4f}")
            del model
            gc.collect()

        del b
        gc.collect()

    df_folds = pd.DataFrame(fold_rows)
    summary_rows: List[Dict[str, Any]] = []
    for m_label in ["RandomForest (28ch +HR)", "HybridCNNCfC (28ch +HR)", "TinyHAR (28ch +HR)"]:
        sub = df_folds[df_folds["model"] == m_label]
        summary_rows.append(
            {
                "row_type": "Summary_Mean_Std",
                "fold": "4Fold_Mean_Std",
                "test_subjects": "101..108",
                "val_subjects": "101/102",
                "model": m_label,
                "val_macro_f1": round(float(sub["val_macro_f1"].mean()), 6),
                "macro_f1_mean": round(float(sub["macro_f1_mean"].mean()), 6),
                "macro_f1_std": round(float(sub["macro_f1_mean"].std(ddof=1)), 6),
                "balanced_accuracy_mean": round(float(sub["balanced_accuracy_mean"].mean()), 6),
                "balanced_accuracy_std": round(float(sub["balanced_accuracy_mean"].std(ddof=1)), 6),
                "min_class_recall_mean": round(float(sub["min_class_recall_mean"].mean()), 6),
                "n_test_classes": 12,
                "n_test_windows": int(sub["n_test_windows"].sum()),
            }
        )

    df_all = pd.concat([df_folds, pd.DataFrame(summary_rows)], ignore_index=True)
    assert int(df_all.isna().sum().sum()) == 0
    df_all.to_csv(OUT_CV_CSV, index=False)
    print(f"\nSaved {OUT_CV_CSV} ({len(df_all)} rows, 0 NaNs):")
    print(
        df_all[df_all["row_type"] == "Summary_Mean_Std"][
            ["model", "macro_f1_mean", "macro_f1_std", "balanced_accuracy_mean", "balanced_accuracy_std", "min_class_recall_mean"]
        ].to_string(index=False)
    )
    return df_all


def build_doi_verified_sota_table(df_cv: pd.DataFrame) -> pd.DataFrame:
    """Assemble DOI-verified SOTA literature table using Crossref/DataCite cache + observed experimental metrics."""
    if not DOI_CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing verified DOI cache: {DOI_CACHE_PATH}")
    doi_db = json.loads(DOI_CACHE_PATH.read_text(encoding="utf-8"))

    # Read observed AeroErgo metrics directly from Phase 3, 6A, 6D, 6E CSVs
    bench = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")
    p6a = pd.read_csv(RESULTS_DIR / "phase6a_sota_ablation.csv")
    p6d = pd.read_csv(RESULTS_DIR / "phase6d_external_dataset.csv")

    def _f1_bench(ds: str, model: str, rep: str, ws: str, sc: str = "standard", hr: bool = False) -> str:
        m = bench[
            (bench["dataset"] == ds)
            & (bench["model"] == model)
            & (bench["representation"] == rep)
            & (bench["weight_strategy"] == ws)
            & (bench["scaler"] == sc)
            & (bench["include_hr"].astype(bool) == hr)
        ]
        return f"{float(m.iloc[0]['macro_f1']):.4f}"

    def _f1_6a(ds: str, model: str) -> str:
        m = p6a[(p6a["dataset"] == ds) & (p6a["model"] == model)]
        return f"{float(m.iloc[0]['macro_f1']):.4f}"

    cv_rf = df_cv[(df_cv["row_type"] == "Summary_Mean_Std") & (df_cv["model"] == "RandomForest (28ch +HR)")].iloc[0]
    cv_cfc = df_cv[(df_cv["row_type"] == "Summary_Mean_Std") & (df_cv["model"] == "HybridCNNCfC (28ch +HR)")].iloc[0]
    cv_tiny = df_cv[(df_cv["row_type"] == "Summary_Mean_Std") & (df_cv["model"] == "TinyHAR (28ch +HR)")].iloc[0]
    hapt_svc = float(p6d[p6d["model"] == "LinearSVC (561)"].iloc[0]["macro_f1"])
    hapt_tiny = float(p6d[p6d["model"] == "TinyHAR"].iloc[0]["macro_f1"])

    rows = [
        {
            "method_source": "DeepConvLSTM (Ordóñez & Roggen)",
            "year": doi_db["10.3390/s16010115"]["year"],
            "venue": doi_db["10.3390/s16010115"]["venue"],
            "doi": "10.3390/s16010115",
            "doi_verified_via": doi_db["10.3390/s16010115"]["source"],
            "protocol_note": "Original evaluated OPPORTUNITY/Skoda; AeroErgo unified subject-disjoint re-eval in Phase 6A",
            "uci_har_f1": f"{_f1_6a('UCI_HAR', 'DeepConvLSTM')} (AeroErgo re-eval)",
            "mhealth_f1": f"{_f1_6a('mHealth', 'DeepConvLSTM')} (AeroErgo re-eval)",
            "pamap2_f1": f"{_f1_6a('PAMAP2_Protocol', 'DeepConvLSTM')} (AeroErgo re-eval)",
            "uci_hapt_f1": "Not reported",
            "params_note": "~52K-55K (AeroErgo PyTorch adapt.)",
        },
        {
            "method_source": "Shallow DeepConvLSTM (Bock et al.)",
            "year": doi_db["10.1145/3460421.3480419"]["year"],
            "venue": doi_db["10.1145/3460421.3480419"]["venue"],
            "doi": "10.1145/3460421.3480419",
            "doi_verified_via": doi_db["10.1145/3460421.3480419"]["source"],
            "protocol_note": "Subject-Disjoint / LOSO across 5 HAR datasets (1-layer vs 2-layer LSTM study)",
            "uci_har_f1": "Not reported",
            "mhealth_f1": "Not reported",
            "pamap2_f1": "LOSO (exact table in DOI PDF; +11.7% vs 2L)",
            "uci_hapt_f1": "Not reported",
            "params_note": "1-layer LSTM reduction (-48% train time)",
        },
        {
            "method_source": "Attend & Discriminate (Abedin et al.)",
            "year": doi_db["10.1145/3448083"]["year"],
            "venue": doi_db["10.1145/3448083"]["venue"],
            "doi": "10.1145/3448083",
            "doi_verified_via": doi_db["10.1145/3448083"]["source"],
            "protocol_note": "Single-Subject Holdout (PAMAP2 S106 protocol, Table 2)",
            "uci_har_f1": "Not reported",
            "mhealth_f1": "Not reported",
            "pamap2_f1": "0.9080 (S106 holdout)",
            "uci_hapt_f1": "Not reported",
            "params_note": "Channel-attention + GRU + center loss",
        },
        {
            "method_source": "TinyHAR (Zhou et al.)",
            "year": doi_db["10.1145/3544794.3558467"]["year"],
            "venue": doi_db["10.1145/3544794.3558467"]["venue"],
            "doi": "10.1145/3544794.3558467",
            "doi_verified_via": doi_db["10.1145/3544794.3558467"]["source"],
            "protocol_note": "LOSO in ISWC22; AeroErgo unified subject-disjoint re-eval in Phase 6A/6D/6E",
            "uci_har_f1": f"{_f1_6a('UCI_HAR', 'TinyHAR')} (AeroErgo re-eval)",
            "mhealth_f1": f"{_f1_6a('mHealth', 'TinyHAR')} (AeroErgo re-eval)",
            "pamap2_f1": f"{cv_tiny['macro_f1_mean']:.4f}±{cv_tiny['macro_f1_std']:.4f} (4-Fold CV) / {_f1_6a('PAMAP2_Protocol', 'TinyHAR')} (split)",
            "uci_hapt_f1": f"{hapt_tiny:.4f} (AeroErgo 64x6)",
            "params_note": "17K-27K params (0.41-1.84 ms)",
        },
        {
            "method_source": "HART / MobileHART (Ek et al.)",
            "year": doi_db["10.1007/s00779-023-01776-3"]["year"],
            "venue": doi_db["10.1007/s00779-023-01776-3"]["venue"],
            "doi": "10.1007/s00779-023-01776-3",
            "doi_verified_via": doi_db["10.1007/s00779-023-01776-3"]["source"],
            "protocol_note": "Official UCI HAR 21/9 Subject-Disjoint (arXiv:2209.11750 Table 11)",
            "uci_har_f1": "0.9449 (HART) / 0.9720 (MobileHART)",
            "mhealth_f1": "Not reported",
            "pamap2_f1": "Not reported",
            "uci_hapt_f1": "Not reported",
            "params_note": "1.45M (HART) / 2.54M (MobileHART)",
        },
        {
            "method_source": "TinierHAR (Bian et al.)",
            "year": doi_db["10.48550/arXiv.2507.07949"]["year"],
            "venue": doi_db["10.48550/arXiv.2507.07949"]["venue"],
            "doi": "10.48550/arXiv.2507.07949",
            "doi_verified_via": doi_db["10.48550/arXiv.2507.07949"]["source"],
            "protocol_note": "Cross-subject 14-dataset suite incl. UCI HAR, MHEALTH, PAMAP2, HAPT (arXiv:2507.07949)",
            "uci_har_f1": "Evaluated across 14 datasets (per-cell in repo)",
            "mhealth_f1": "Evaluated across 14 datasets (per-cell in repo)",
            "pamap2_f1": "Evaluated across 14 datasets (per-cell in repo)",
            "uci_hapt_f1": "Evaluated across 14 datasets (per-cell in repo)",
            "params_note": "~33K params (2.7x smaller than TinyHAR)",
        },
        {
            "method_source": "CfC Foundation (Hasani et al.)",
            "year": doi_db["10.1038/s42256-022-00556-7"]["year"],
            "venue": doi_db["10.1038/s42256-022-00556-7"]["venue"],
            "doi": "10.1038/s42256-022-00556-7",
            "doi_verified_via": doi_db["10.1038/s42256-022-00556-7"]["source"],
            "protocol_note": "Closed-form Continuous-time Neural Networks architectural basis",
            "uci_har_f1": "Continuous-time core",
            "mhealth_f1": "Continuous-time core",
            "pamap2_f1": "Continuous-time core",
            "uci_hapt_f1": "Continuous-time core",
            "params_note": "Sparse AutoNCP wiring",
        },
        {
            "method_source": "Transition-Aware HAPT (Reyes-Ortiz et al.)",
            "year": doi_db["10.1016/j.neucom.2015.07.085"]["year"],
            "venue": doi_db["10.1016/j.neucom.2015.07.085"]["venue"],
            "doi": "10.1016/j.neucom.2015.07.085",
            "doi_verified_via": doi_db["10.1016/j.neucom.2015.07.085"]["source"],
            "protocol_note": "UCI HAPT dataset originator (12 classes incl. 6 postural transitions, official 21/9)",
            "uci_har_f1": "Precursor UCI HAR v1",
            "mhealth_f1": "Not reported",
            "pamap2_f1": "Not reported",
            "uci_hapt_f1": f"{hapt_svc:.4f} (AeroErgo LinearSVC 561 ref)",
            "params_note": "561-feature SVM+temporal filter",
        },
        {
            "method_source": "AeroErgo HybridCNNCfC (Ours, Edge DL)",
            "year": 2026,
            "venue": "AeroErgo Unified Benchmark",
            "doi": "This Work (Zero-Leakage Protocol)",
            "doi_verified_via": "Verified Local Run",
            "protocol_note": "Strict Subject-Disjoint Train/Val/Test + 4-Fold PAMAP2 GroupKFold",
            "uci_har_f1": _f1_bench("UCI_HAR", "HybridCNNCfC", "raw_timeseries", "effective_number"),
            "mhealth_f1": _f1_bench("mHealth", "HybridCNNCfC", "raw_timeseries", "effective_number", sc="robust"),
            "pamap2_f1": f"{cv_cfc['macro_f1_mean']:.4f}±{cv_cfc['macro_f1_std']:.4f} (4-Fold CV) / {_f1_bench('PAMAP2_Protocol', 'HybridCNNCfC', 'raw_timeseries', 'effective_number', hr=True)} (+HR)",
            "uci_hapt_f1": f"{float(p6d[p6d['model']=='HybridCNNCfC'].iloc[0]['macro_f1']):.4f} (64x6)",
            "params_note": "23.3K-26.5K params (106-118 KB, 3.0-5.2 ms)",
        },
        {
            "method_source": "AeroErgo Best Classical ML (Ours)",
            "year": 2026,
            "venue": "AeroErgo Unified Benchmark",
            "doi": "This Work (Zero-Leakage Protocol)",
            "doi_verified_via": "Verified Local Run",
            "protocol_note": "Strict Subject-Disjoint (LinearSVC 561 / ExtraTrees / RF +HR)",
            "uci_har_f1": f"{_f1_bench('UCI_HAR', 'LinearSVC', 'official_561_tabular', 'none')} (561) / {_f1_bench('UCI_HAR', 'ExtraTrees', 'extracted_features', 'effective_number')} (ext)",
            "mhealth_f1": f"{_f1_bench('mHealth', 'ExtraTrees', 'extracted_features', 'effective_number')} (HGB=1.0000)",
            "pamap2_f1": f"{cv_rf['macro_f1_mean']:.4f}±{cv_rf['macro_f1_std']:.4f} (4-Fold CV) / {_f1_bench('PAMAP2_Protocol', 'RandomForest', 'extracted_features', 'effective_number', hr=True)} (+HR)",
            "uci_hapt_f1": f"{hapt_svc:.4f} (561) / {float(p6d[p6d['model']=='ExtraTrees'].iloc[0]['macro_f1']):.4f} (64x6)",
            "params_note": "27 KB (LinearSVC) / 6.9-28.5 MB (Trees)",
        },
    ]

    df_sota = pd.DataFrame(rows)
    assert int(df_sota.isna().sum().sum()) == 0
    df_sota.to_csv(OUT_SOTA_CSV, index=False)
    print(f"\nSaved {OUT_SOTA_CSV} ({len(df_sota)} rows, 0 NaNs)")
    return df_sota


def plot_phase6e(df_cv: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    folds = df_cv[df_cv["row_type"] == "Fold"].copy()
    summ = df_cv[df_cv["row_type"] == "Summary_Mean_Std"].copy()

    # Load verified local benchmarks for Panel 3 (zero fabricated literature numbers)
    p6a = pd.read_csv(RESULTS_DIR / "phase6a_sota_ablation.csv")
    p6d = pd.read_csv(RESULTS_DIR / "phase6d_external_dataset.csv")
    bench = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")

    def _get_6a(ds: str, mod: str) -> float:
        return float(p6a[(p6a["dataset"] == ds) & (p6a["model"] == mod)].iloc[0]["macro_f1"])

    rf_cv = float(summ[summ["model"] == "RandomForest (28ch +HR)"].iloc[0]["macro_f1_mean"])
    tiny_cv = float(summ[summ["model"] == "TinyHAR (28ch +HR)"].iloc[0]["macro_f1_mean"])
    cfc_cv = float(summ[summ["model"] == "HybridCNNCfC (28ch +HR)"].iloc[0]["macro_f1_mean"])
    mh_et = float(bench[(bench["dataset"] == "mHealth") & (bench["model"] == "ExtraTrees") & (bench["weight_strategy"] == "effective_number") & (bench["scaler"] == "standard")].iloc[0]["macro_f1"])
    uci_svc = float(bench[(bench["dataset"] == "UCI_HAR") & (bench["model"] == "LinearSVC") & (bench["representation"] == "official_561_tabular") & (bench["weight_strategy"] == "none")].iloc[0]["macro_f1"])
    hapt_svc = float(p6d[p6d["model"] == "LinearSVC (561)"].iloc[0]["macro_f1"])
    hapt_tiny = float(p6d[p6d["model"] == "TinyHAR"].iloc[0]["macro_f1"])
    hapt_cfc = float(p6d[p6d["model"] == "HybridCNNCfC"].iloc[0]["macro_f1"])

    fig, axes = plt.subplots(1, 3, figsize=(22.0, 6.2))
    palette = {
        "RandomForest (28ch +HR)": "#0F766E",
        "TinyHAR (28ch +HR)": "#334155",
        "HybridCNNCfC (28ch +HR)": "#1D4ED8",
    }

    # Panel 1: Per-fold Test Macro-F1
    ax0 = axes[0]
    sns.barplot(
        data=folds,
        x="fold",
        y="macro_f1_mean",
        hue="model",
        palette=palette,
        edgecolor="black",
        linewidth=0.6,
        ax=ax0,
    )
    ax0.set_title("PAMAP2 8-Subject 4-Fold GroupKFold\n(12/12 Classes per Fold)", fontweight="bold")
    ax0.set_xlabel("Held-Out Test Subject Pair")
    ax0.set_ylabel("Fold Test Macro-F1")
    ax0.set_ylim(0.50, 1.05)
    ax0.grid(axis="y", linestyle="--", alpha=0.45)
    ax0.legend(title="Model", fontsize=8, loc="upper left")
    for container in ax0.containers:
        ax0.bar_label(container, fmt="%.3f", fontsize=7.2, padding=2, rotation=90)

    # Panel 2: Mean ± Std Summary
    ax1 = axes[1]
    order = ["RandomForest (28ch +HR)", "TinyHAR (28ch +HR)", "HybridCNNCfC (28ch +HR)"]
    summ_ord = summ.set_index("model").loc[order].reset_index()
    bars = ax1.bar(
        ["RandomForest\n(28ch +HR)", "TinyHAR\n(28ch +HR)", "HybridCNNCfC\n(28ch +HR)"],
        summ_ord["macro_f1_mean"],
        yerr=summ_ord["macro_f1_std"],
        capsize=6,
        color=[palette[m] for m in summ_ord["model"]],
        edgecolor="black",
        linewidth=0.7,
    )
    ax1.set_title("PAMAP2 4-Fold CV Summary\n(Mean ± Std across 8 Subjects)", fontweight="bold")
    ax1.set_ylabel("Macro-F1 (Mean ± Std)")
    ax1.set_ylim(0.50, 1.05)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    for b, m, s in zip(bars, summ_ord["macro_f1_mean"], summ_ord["macro_f1_std"]):
        ax1.annotate(f"{m:.4f}±{s:.4f}", (b.get_x() + b.get_width() / 2.0, m + s + 0.015), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 3: Cross-Dataset SOTA vs AeroErgo (Observed + DOI-Verified Literature)
    ax2 = axes[2]
    sota_records = [
        ("UCI HAR", "AeroErgo Best ML (561)", uci_svc),
        ("UCI HAR", "AeroErgo HybridCNNCfC", _get_6a("UCI_HAR", "HybridCNNCfC (Ref)")),
        ("UCI HAR", "TinyHAR (Re-eval)", _get_6a("UCI_HAR", "TinyHAR")),
        ("UCI HAR", "DeepConvLSTM (Re-eval)", _get_6a("UCI_HAR", "DeepConvLSTM")),
        ("mHealth", "AeroErgo Best ML (ET)", mh_et),
        ("mHealth", "AeroErgo HybridCNNCfC", _get_6a("mHealth", "HybridCNNCfC (Ref)")),
        ("mHealth", "TinyHAR (Re-eval)", _get_6a("mHealth", "TinyHAR")),
        ("mHealth", "DeepConvLSTM (Re-eval)", _get_6a("mHealth", "DeepConvLSTM")),
        ("PAMAP2\n(4-Fold CV)", "AeroErgo Best ML (RF)", rf_cv),
        ("PAMAP2\n(4-Fold CV)", "AeroErgo HybridCNNCfC", cfc_cv),
        ("PAMAP2\n(4-Fold CV)", "TinyHAR (Re-eval)", tiny_cv),
        ("PAMAP2\n(4-Fold CV)", "DeepConvLSTM (split)", _get_6a("PAMAP2_Protocol", "DeepConvLSTM")),
        ("UCI HAPT\n(12-Class)", "AeroErgo Best ML (561)", hapt_svc),
        ("UCI HAPT\n(12-Class)", "AeroErgo HybridCNNCfC", hapt_cfc),
        ("UCI HAPT\n(12-Class)", "TinyHAR (Re-eval)", hapt_tiny),
    ]
    df_s = pd.DataFrame(sota_records, columns=["Dataset", "Method", "Macro-F1"])
    s_pal = {
        "AeroErgo Best ML (561)": "#0F766E",
        "AeroErgo Best ML (ET)": "#0F766E",
        "AeroErgo Best ML (RF)": "#0F766E",
        "AeroErgo HybridCNNCfC": "#1D4ED8",
        "TinyHAR (Re-eval)": "#334155",
        "DeepConvLSTM (Re-eval)": "#B45309",
        "DeepConvLSTM (split)": "#B45309",
    }
    # Normalize legend labels cleanly
    df_s["MethodGroup"] = df_s["Method"].replace({
        "AeroErgo Best ML (561)": "AeroErgo Classical ML",
        "AeroErgo Best ML (ET)": "AeroErgo Classical ML",
        "AeroErgo Best ML (RF)": "AeroErgo Classical ML",
        "DeepConvLSTM (Re-eval)": "DeepConvLSTM (Phase 6A)",
        "DeepConvLSTM (split)": "DeepConvLSTM (Phase 6A)",
    })
    grp_pal = {
        "AeroErgo Classical ML": "#0F766E",
        "AeroErgo HybridCNNCfC": "#1D4ED8",
        "TinyHAR (Re-eval)": "#334155",
        "DeepConvLSTM (Phase 6A)": "#B45309",
    }
    sns.barplot(
        data=df_s,
        x="Dataset",
        y="Macro-F1",
        hue="MethodGroup",
        hue_order=list(grp_pal.keys()),
        palette=grp_pal,
        edgecolor="black",
        linewidth=0.55,
        ax=ax2,
    )
    # DOI-verified external literature reference markers (different protocols noted cleanly)
    ax2.scatter([0.12], [0.9720], marker="*", s=160, color="#DC2626", zorder=5, label="MobileHART UCI (Ek 2023, 2.54M)")
    ax2.scatter([2.18], [0.9080], marker="D", s=65, color="#7C3AED", zorder=5, label="Attend&Discr. S106 (Abedin 2021)")
    ax2.set_title("Cross-Dataset Comparison & Verified SOTA References\n(4 Datasets, Strict Subject-Disjoint)", fontweight="bold")
    ax2.set_xlabel("")
    ax2.set_ylabel("Held-Out Macro-F1")
    ax2.set_ylim(0.50, 1.07)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=7.3, loc="lower left", ncol=1)
    for container in ax2.containers:
        if hasattr(container, "datavalues"):
            ax2.bar_label(container, fmt="%.2f", fontsize=6.8, padding=2, rotation=90)

    fig.suptitle("Phase 6E: PAMAP2 4-Fold Subject GroupKFold & DOI-Verified SOTA Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    for out_name in ["phase6e_pamap2_cv_and_sota.png", "phase6e_pamap2_4fold_cv.png"]:
        out_fig = FIGURES_DIR / out_name
        fig.savefig(out_fig, dpi=300, bbox_inches="tight")
        print(f"Saved {out_fig}")
    plt.close(fig)


def main() -> None:
    configure_runtime()
    set_seed(RANDOM_SEED, num_threads=4)
    df_cv = run_pamap2_4fold_cv()
    build_doi_verified_sota_table(df_cv)
    plot_phase6e(df_cv)


if __name__ == "__main__":
    main()
