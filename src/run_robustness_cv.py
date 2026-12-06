"""Phase 5 statistical robustness validation: mHealth 5-Fold GroupKFold, 3-seed stability, & non-parametric tests."""

from __future__ import annotations

import argparse
import gc
import time
from typing import Any, Dict, List, Tuple

from src.config import RANDOM_SEED, RESULTS_DIR, configure_runtime

configure_runtime()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import binomtest, friedmanchisquare, wilcoxon

from src.data import (
    ChannelScaler,
    DatasetBundle,
    compute_class_weights,
    load_mhealth,
    load_pamap2,
    load_uci_har,
    to_sklearn_class_weight,
)
from src.features import extract_window_features
from src.models import BaselineLSTM, HybridCNNCfC, build_classical_model
from src.training import compute_classification_metrics, predict_torch, set_seed, train_torch_model

FOLDS_SEEDS_CSV = RESULTS_DIR / "robustness_folds_seeds.csv"
STATS_CSV = RESULTS_DIR / "robustness_stats.csv"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"

SEEDS: List[int] = [42, 123, 2026]
MHEALTH_FOLDS: List[Dict[str, Any]] = [
    {"fold": 0, "test": [1, 2], "val": [3, 4], "train": [5, 6, 7, 8, 9, 10]},
    {"fold": 1, "test": [3, 4], "val": [5, 6], "train": [1, 2, 7, 8, 9, 10]},
    {"fold": 2, "test": [5, 6], "val": [7, 8], "train": [1, 2, 3, 4, 9, 10]},
    {"fold": 3, "test": [7, 8], "val": [9, 10], "train": [1, 2, 3, 4, 5, 6]},
    {"fold": 4, "test": [9, 10], "val": [7, 8], "train": [1, 2, 3, 4, 5, 6]},
]


def _load_existing_keys() -> set[Tuple[str, str, str, int, int]]:
    if not FOLDS_SEEDS_CSV.exists():
        return set()
    df = pd.read_csv(FOLDS_SEEDS_CSV)
    return {
        (str(r.experiment), str(r.dataset), str(r.model), int(r.fold), int(r.seed))
        for r in df.itertuples(index=False)
    }


def _append_row(row: Dict[str, Any], existing_keys: set) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(FOLDS_SEEDS_CSV, mode="a", header=not FOLDS_SEEDS_CSV.exists(), index=False)
    existing_keys.add((str(row["experiment"]), str(row["dataset"]), str(row["model"]), int(row["fold"]), int(row["seed"])))


def _eval_classical_fold(
    bundle: DatasetBundle,
    model_name: str,
    weight_strategy: str,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    F_tr = extract_window_features(bundle.train.X)
    F_va = extract_window_features(bundle.val.X)
    F_te = extract_window_features(bundle.test.X)
    fs = ChannelScaler(scaler_type=bundle.scaler_type).fit(F_tr)
    F_tr = fs.transform(F_tr, inplace=True)
    F_va = fs.transform(F_va, inplace=True)
    F_te = fs.transform(F_te, inplace=True)

    cw = None
    if weight_strategy != "none":
        cw = to_sklearn_class_weight(compute_class_weights(bundle.train.y, bundle.num_classes, strategy=weight_strategy, beta=0.999))
    clf = build_classical_model(model_name, class_weight_dict=cw, seed=seed)
    t0 = time.perf_counter()
    clf.fit(F_tr, bundle.train.y)
    tr_sec = float(time.perf_counter() - t0)

    va_sum, _, _ = compute_classification_metrics(bundle.val.y, clf.predict(F_va), bundle.class_names)
    te_pred = clf.predict(F_te)
    te_sum, _, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)
    return va_sum, te_sum, te_pred


def _eval_dl_fold(
    bundle: DatasetBundle,
    model_name: str,
    weight_strategy: str,
    seed: int,
    epochs: int,
    batch_size: int,
    patience: int,
) -> Tuple[float, Dict[str, Any], np.ndarray, float]:
    set_seed(seed=seed, num_threads=4)
    in_ch = len(bundle.channel_names)
    if model_name == "CausalLSTM":
        model = BaselineLSTM(in_ch, bundle.num_classes, hidden_size=64, num_layers=2, dropout=0.25, bidirectional=False)
    elif model_name == "BiLSTM":
        model = BaselineLSTM(in_ch, bundle.num_classes, hidden_size=64, num_layers=2, dropout=0.25, bidirectional=True)
    elif model_name == "HybridCNNCfC":
        model = HybridCNNCfC(in_ch, bundle.num_classes, cfc_units=48, cfc_out=24, dropout=0.2, seed=seed)
    else:
        raise ValueError(model_name)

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
        seed=seed,
    )
    te_pred = predict_torch(model, bundle.test.X, batch_size=256)
    te_sum, _, _ = compute_classification_metrics(bundle.test.y, te_pred, bundle.class_names)
    return tr_info["best_val_macro_f1"], te_sum, te_pred, tr_info["train_time_sec"]


def run_mhealth_5fold(existing_keys: set) -> None:
    print("\n" + "=" * 92)
    print("PART A: mHEALTH 5-FOLD SUBJECT GROUPKFOLD (ALL 10 SUBJECTS IN HELD-OUT TEST FOLDS)")
    print("=" * 92)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = PREDICTIONS_DIR / "mhealth_5fold_oof.npz"
    oof_store: Dict[str, List[np.ndarray]] = {
        "y_true": [],
        "ExtraTrees": [],
        "LinearSVC": [],
        "CausalLSTM": [],
        "HybridCNNCfC": [],
    }
    collect_oof = not oof_path.exists()

    for fcfg in MHEALTH_FOLDS:
        fid = fcfg["fold"]
        assert not (set(fcfg["train"]) & set(fcfg["val"]))
        assert not (set(fcfg["train"]) & set(fcfg["test"]))
        assert not (set(fcfg["val"]) & set(fcfg["test"]))

        need_std = any(("mHealth_5Fold_GroupKFold", "mHealth", m, fid, RANDOM_SEED) not in existing_keys for m in ["ExtraTrees", "LinearSVC", "CausalLSTM"])
        need_rob = ("mHealth_5Fold_GroupKFold", "mHealth", "HybridCNNCfC", fid, RANDOM_SEED) not in existing_keys

        if need_std or collect_oof:
            b_std = load_mhealth(
                scaler_type="standard",
                train_subjects=fcfg["train"],
                val_subjects=fcfg["val"],
                test_subjects=fcfg["test"],
            )
            if collect_oof:
                oof_store["y_true"].append(b_std.test.y.copy())

            for m in ["ExtraTrees", "LinearSVC"]:
                k = ("mHealth_5Fold_GroupKFold", "mHealth", m, fid, RANDOM_SEED)
                if k not in existing_keys or collect_oof:
                    va_sum, te_sum, te_pred = _eval_classical_fold(b_std, m, "effective_number", RANDOM_SEED)
                    if collect_oof:
                        oof_store[m].append(te_pred)
                    if k not in existing_keys:
                        _append_row(
                            {
                                "experiment": "mHealth_5Fold_GroupKFold",
                                "dataset": "mHealth",
                                "model": m,
                                "scaler": "standard",
                                "include_hr": False,
                                "weight_strategy": "effective_number",
                                "fold": fid,
                                "test_subjects": str(fcfg["test"]),
                                "seed": RANDOM_SEED,
                                "val_macro_f1": round(va_sum["macro_f1"], 6),
                                "accuracy": round(te_sum["accuracy"], 6),
                                "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                                "macro_f1": round(te_sum["macro_f1"], 6),
                                "min_class_recall": round(te_sum["min_class_recall"], 6),
                            },
                            existing_keys,
                        )
                        print(f"  [Fold {fid} test={fcfg['test']}] {m:13s} | MacroF1={te_sum['macro_f1']:.4f} | BalAcc={te_sum['balanced_accuracy']:.4f} | MinRec={te_sum['min_class_recall']:.4f}")

            k_lstm = ("mHealth_5Fold_GroupKFold", "mHealth", "CausalLSTM", fid, RANDOM_SEED)
            if k_lstm not in existing_keys or collect_oof:
                vf1, te_sum, te_pred, _ = _eval_dl_fold(b_std, "CausalLSTM", "effective_number", RANDOM_SEED, epochs=25, batch_size=128, patience=6)
                if collect_oof:
                    oof_store["CausalLSTM"].append(te_pred)
                if k_lstm not in existing_keys:
                    _append_row(
                        {
                            "experiment": "mHealth_5Fold_GroupKFold",
                            "dataset": "mHealth",
                            "model": "CausalLSTM",
                            "scaler": "standard",
                            "include_hr": False,
                            "weight_strategy": "effective_number",
                            "fold": fid,
                            "test_subjects": str(fcfg["test"]),
                            "seed": RANDOM_SEED,
                            "val_macro_f1": round(vf1, 6),
                            "accuracy": round(te_sum["accuracy"], 6),
                            "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                            "macro_f1": round(te_sum["macro_f1"], 6),
                            "min_class_recall": round(te_sum["min_class_recall"], 6),
                        },
                        existing_keys,
                    )
                    print(f"  [Fold {fid} test={fcfg['test']}] CausalLSTM    | MacroF1={te_sum['macro_f1']:.4f} | BalAcc={te_sum['balanced_accuracy']:.4f} | MinRec={te_sum['min_class_recall']:.4f}")
            del b_std
            gc.collect()

        k_ncp = ("mHealth_5Fold_GroupKFold", "mHealth", "HybridCNNCfC", fid, RANDOM_SEED)
        if k_ncp not in existing_keys or collect_oof:
            b_rob = load_mhealth(
                scaler_type="robust",
                train_subjects=fcfg["train"],
                val_subjects=fcfg["val"],
                test_subjects=fcfg["test"],
            )
            vf1, te_sum, te_pred, _ = _eval_dl_fold(b_rob, "HybridCNNCfC", "effective_number", RANDOM_SEED, epochs=25, batch_size=128, patience=6)
            if collect_oof:
                oof_store["HybridCNNCfC"].append(te_pred)
            if k_ncp not in existing_keys:
                _append_row(
                    {
                        "experiment": "mHealth_5Fold_GroupKFold",
                        "dataset": "mHealth",
                        "model": "HybridCNNCfC",
                        "scaler": "robust",
                        "include_hr": False,
                        "weight_strategy": "effective_number",
                        "fold": fid,
                        "test_subjects": str(fcfg["test"]),
                        "seed": RANDOM_SEED,
                        "val_macro_f1": round(vf1, 6),
                        "accuracy": round(te_sum["accuracy"], 6),
                        "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                        "macro_f1": round(te_sum["macro_f1"], 6),
                        "min_class_recall": round(te_sum["min_class_recall"], 6),
                    },
                    existing_keys,
                )
                print(f"  [Fold {fid} test={fcfg['test']}] HybridCNNCfC  | MacroF1={te_sum['macro_f1']:.4f} | BalAcc={te_sum['balanced_accuracy']:.4f} | MinRec={te_sum['min_class_recall']:.4f}")
            del b_rob
            gc.collect()

    if collect_oof and oof_store["y_true"]:
        np.savez_compressed(
            oof_path,
            y_true=np.concatenate(oof_store["y_true"]),
            ExtraTrees=np.concatenate(oof_store["ExtraTrees"]),
            LinearSVC=np.concatenate(oof_store["LinearSVC"]),
            CausalLSTM=np.concatenate(oof_store["CausalLSTM"]),
            HybridCNNCfC=np.concatenate(oof_store["HybridCNNCfC"]),
        )
        print(f"  Saved mHealth 5-fold OOF predictions -> {oof_path}")


def run_multiseed_stability(existing_keys: set) -> None:
    print("\n" + "=" * 92)
    print("PART B: MULTI-SEED STABILITY (SEEDS = 42, 123, 2026 ON UCI HAR & PAMAP2)")
    print("=" * 92)

    # 1. UCI HAR 3-seed
    uci_models = ["ExtraTrees (extracted)", "BiLSTM", "HybridCNNCfC"]
    uci_pred_path = PREDICTIONS_DIR / "uci_har_seed42_preds.npz"
    if any(("MultiSeed_Stability", "UCI_HAR", m, 0, s) not in existing_keys for m in uci_models for s in SEEDS) or not uci_pred_path.exists():
        b_uci = load_uci_har(scaler_type="standard", include_tabular=True)
        uci_s42: Dict[str, np.ndarray] = {"y_true": b_uci.test.y.copy()}

        # LinearSVC 561 deterministic baseline for McNemar comparison
        cw_561 = to_sklearn_class_weight(compute_class_weights(b_uci.train.y, b_uci.num_classes, strategy="effective_number", beta=0.999))
        svc561 = build_classical_model("LinearSVC", class_weight_dict=cw_561, seed=42)
        svc561.fit(b_uci.train.X_tabular, b_uci.train.y)
        uci_s42["LinearSVC_561"] = svc561.predict(b_uci.test.X_tabular)

        for seed in SEEDS:
            k_et = ("MultiSeed_Stability", "UCI_HAR", "ExtraTrees (extracted)", 0, seed)
            if k_et not in existing_keys or (seed == 42 and not uci_pred_path.exists()):
                va_sum, te_sum, te_pred = _eval_classical_fold(b_uci, "ExtraTrees", "effective_number", seed)
                if seed == 42:
                    uci_s42["ExtraTrees"] = te_pred
                if k_et not in existing_keys:
                    _append_row(
                        {
                            "experiment": "MultiSeed_Stability",
                            "dataset": "UCI_HAR",
                            "model": "ExtraTrees (extracted)",
                            "scaler": "standard",
                            "include_hr": False,
                            "weight_strategy": "effective_number",
                            "fold": 0,
                            "test_subjects": "official_9",
                            "seed": seed,
                            "val_macro_f1": round(va_sum["macro_f1"], 6),
                            "accuracy": round(te_sum["accuracy"], 6),
                            "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                            "macro_f1": round(te_sum["macro_f1"], 6),
                            "min_class_recall": round(te_sum["min_class_recall"], 6),
                        },
                        existing_keys,
                    )
                    print(f"  [UCI HAR seed={seed}] ExtraTrees   | MacroF1={te_sum['macro_f1']:.4f}")

            for dl_m in ["BiLSTM", "HybridCNNCfC"]:
                k_dl = ("MultiSeed_Stability", "UCI_HAR", dl_m, 0, seed)
                if k_dl not in existing_keys or (seed == 42 and not uci_pred_path.exists()):
                    vf1, te_sum, te_pred, _ = _eval_dl_fold(b_uci, dl_m, "effective_number", seed, epochs=30, batch_size=128, patience=7)
                    if seed == 42:
                        uci_s42[dl_m] = te_pred
                    if k_dl not in existing_keys:
                        _append_row(
                            {
                                "experiment": "MultiSeed_Stability",
                                "dataset": "UCI_HAR",
                                "model": dl_m,
                                "scaler": "standard",
                                "include_hr": False,
                                "weight_strategy": "effective_number",
                                "fold": 0,
                                "test_subjects": "official_9",
                                "seed": seed,
                                "val_macro_f1": round(vf1, 6),
                                "accuracy": round(te_sum["accuracy"], 6),
                                "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                                "macro_f1": round(te_sum["macro_f1"], 6),
                                "min_class_recall": round(te_sum["min_class_recall"], 6),
                            },
                            existing_keys,
                        )
                        print(f"  [UCI HAR seed={seed}] {dl_m:12s} | MacroF1={te_sum['macro_f1']:.4f}")

        if not uci_pred_path.exists() and len(uci_s42) >= 4:
            np.savez_compressed(uci_pred_path, **uci_s42)
        del b_uci
        gc.collect()

    # 2. PAMAP2 3-seed
    p2_pred_path = PREDICTIONS_DIR / "pamap2_seed42_preds.npz"
    p2_s42: Dict[str, np.ndarray] = {}

    if any(("MultiSeed_Stability", "PAMAP2_Protocol", "HybridCNNCfC (27ch, sqrt_inv)", 0, s) not in existing_keys for s in SEEDS) or not p2_pred_path.exists():
        b_p27 = load_pamap2(scaler_type="standard", include_heart_rate=False)
        p2_s42["y_true"] = b_p27.test.y.copy()
        for seed in SEEDS:
            k = ("MultiSeed_Stability", "PAMAP2_Protocol", "HybridCNNCfC (27ch, sqrt_inv)", 0, seed)
            if k not in existing_keys or (seed == 42 and not p2_pred_path.exists()):
                vf1, te_sum, te_pred, _ = _eval_dl_fold(b_p27, "HybridCNNCfC", "sqrt_inverse", seed, epochs=25, batch_size=256, patience=6)
                if seed == 42:
                    p2_s42["HybridCNNCfC_27"] = te_pred
                if k not in existing_keys:
                    _append_row(
                        {
                            "experiment": "MultiSeed_Stability",
                            "dataset": "PAMAP2_Protocol",
                            "model": "HybridCNNCfC (27ch, sqrt_inv)",
                            "scaler": "standard",
                            "include_hr": False,
                            "weight_strategy": "sqrt_inverse",
                            "fold": 0,
                            "test_subjects": "[105, 106]",
                            "seed": seed,
                            "val_macro_f1": round(vf1, 6),
                            "accuracy": round(te_sum["accuracy"], 6),
                            "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                            "macro_f1": round(te_sum["macro_f1"], 6),
                            "min_class_recall": round(te_sum["min_class_recall"], 6),
                        },
                        existing_keys,
                    )
                    print(f"  [PAMAP2 seed={seed}] HybridCNNCfC (27ch) | MacroF1={te_sum['macro_f1']:.4f}")
        del b_p27
        gc.collect()

    p2_hr_models = ["RandomForest (28ch +HR)", "HybridCNNCfC (28ch +HR)"]
    if any(("MultiSeed_Stability", "PAMAP2_Protocol", m, 0, s) not in existing_keys for m in p2_hr_models for s in SEEDS) or not p2_pred_path.exists():
        b_p28 = load_pamap2(scaler_type="standard", include_heart_rate=True)
        p2_s42.setdefault("y_true", b_p28.test.y.copy())
        for seed in SEEDS:
            k_rf = ("MultiSeed_Stability", "PAMAP2_Protocol", "RandomForest (28ch +HR)", 0, seed)
            if k_rf not in existing_keys or (seed == 42 and not p2_pred_path.exists()):
                va_sum, te_sum, te_pred = _eval_classical_fold(b_p28, "RandomForest", "effective_number", seed)
                if seed == 42:
                    p2_s42["RandomForest_28HR"] = te_pred
                if k_rf not in existing_keys:
                    _append_row(
                        {
                            "experiment": "MultiSeed_Stability",
                            "dataset": "PAMAP2_Protocol",
                            "model": "RandomForest (28ch +HR)",
                            "scaler": "standard",
                            "include_hr": True,
                            "weight_strategy": "effective_number",
                            "fold": 0,
                            "test_subjects": "[105, 106]",
                            "seed": seed,
                            "val_macro_f1": round(va_sum["macro_f1"], 6),
                            "accuracy": round(te_sum["accuracy"], 6),
                            "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                            "macro_f1": round(te_sum["macro_f1"], 6),
                            "min_class_recall": round(te_sum["min_class_recall"], 6),
                        },
                        existing_keys,
                    )
                    print(f"  [PAMAP2 seed={seed}] RandomForest (+HR)  | MacroF1={te_sum['macro_f1']:.4f}")

            k_dl = ("MultiSeed_Stability", "PAMAP2_Protocol", "HybridCNNCfC (28ch +HR)", 0, seed)
            if k_dl not in existing_keys or (seed == 42 and not p2_pred_path.exists()):
                vf1, te_sum, te_pred, _ = _eval_dl_fold(b_p28, "HybridCNNCfC", "effective_number", seed, epochs=25, batch_size=256, patience=6)
                if seed == 42:
                    p2_s42["HybridCNNCfC_28HR"] = te_pred
                if k_dl not in existing_keys:
                    _append_row(
                        {
                            "experiment": "MultiSeed_Stability",
                            "dataset": "PAMAP2_Protocol",
                            "model": "HybridCNNCfC (28ch +HR)",
                            "scaler": "standard",
                            "include_hr": True,
                            "weight_strategy": "effective_number",
                            "fold": 0,
                            "test_subjects": "[105, 106]",
                            "seed": seed,
                            "val_macro_f1": round(vf1, 6),
                            "accuracy": round(te_sum["accuracy"], 6),
                            "balanced_accuracy": round(te_sum["balanced_accuracy"], 6),
                            "macro_f1": round(te_sum["macro_f1"], 6),
                            "min_class_recall": round(te_sum["min_class_recall"], 6),
                        },
                        existing_keys,
                    )
                    print(f"  [PAMAP2 seed={seed}] HybridCNNCfC (+HR)  | MacroF1={te_sum['macro_f1']:.4f}")
        del b_p28
        gc.collect()

    if not p2_pred_path.exists() and len(p2_s42) >= 4:
        np.savez_compressed(p2_pred_path, **p2_s42)


def _mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Tuple[int, int, float, float]:
    c_a = pred_a == y_true
    c_b = pred_b == y_true
    n01 = int(np.sum((~c_a) & c_b))  # A wrong, B right
    n10 = int(np.sum(c_a & (~c_b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        return n01, n10, 0.0, 1.0
    chi2_cc = float(((abs(n01 - n10) - 1.0) ** 2) / n_disc)
    p_val = float(binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return n01, n10, chi2_cc, p_val


def compute_statistical_tests_and_plot() -> None:
    df = pd.read_csv(FOLDS_SEEDS_CSV)
    stat_rows: List[Dict[str, Any]] = []

    # 1. Aggregated Mean +- Std rows
    for (exp, ds, model), grp in df.groupby(["experiment", "dataset", "model"], sort=False):
        stat_rows.append(
            {
                "section": "Summary_Mean_Std",
                "experiment": exp,
                "dataset": ds,
                "comparison": model,
                "n_runs": int(len(grp)),
                "macro_f1_mean": round(float(grp["macro_f1"].mean()), 4),
                "macro_f1_std": round(float(grp["macro_f1"].std(ddof=1)), 4),
                "bal_acc_mean": round(float(grp["balanced_accuracy"].mean()), 4),
                "bal_acc_std": round(float(grp["balanced_accuracy"].std(ddof=1)), 4),
                "min_recall_mean": round(float(grp["min_class_recall"].mean()), 4),
                "min_recall_std": round(float(grp["min_class_recall"].std(ddof=1)), 4),
                "test_name": "mean_std",
                "statistic": np.nan,
                "p_value": np.nan,
                "notes": f"Macro-F1={grp['macro_f1'].mean():.4f}±{grp['macro_f1'].std(ddof=1):.4f}",
            }
        )

    # 2. mHealth 5-Fold Friedman + Paired Wilcoxon
    mh_cv = df[df["experiment"] == "mHealth_5Fold_GroupKFold"].pivot(index="fold", columns="model", values="macro_f1")
    fr_stat, fr_p = friedmanchisquare(mh_cv["ExtraTrees"], mh_cv["LinearSVC"], mh_cv["HybridCNNCfC"], mh_cv["CausalLSTM"])
    stat_rows.append(
        {
            "section": "Hypothesis_Test",
            "experiment": "mHealth_5Fold_GroupKFold",
            "dataset": "mHealth",
            "comparison": "ExtraTrees vs LinearSVC vs HybridCNNCfC vs CausalLSTM",
            "n_runs": 5,
            "macro_f1_mean": np.nan, "macro_f1_std": np.nan, "bal_acc_mean": np.nan, "bal_acc_std": np.nan, "min_recall_mean": np.nan, "min_recall_std": np.nan,
            "test_name": "Friedman_Chi2",
            "statistic": round(float(fr_stat), 4),
            "p_value": float(fr_p),
            "notes": "Non-parametric omnibus across 5 subject folds",
        }
    )

    for a, b in [("ExtraTrees", "HybridCNNCfC"), ("HybridCNNCfC", "CausalLSTM"), ("ExtraTrees", "LinearSVC")]:
        w_stat, w_p = wilcoxon(mh_cv[a].values, mh_cv[b].values)
        stat_rows.append(
            {
                "section": "Hypothesis_Test",
                "experiment": "mHealth_5Fold_GroupKFold",
                "dataset": "mHealth",
                "comparison": f"{a} vs {b}",
                "n_runs": 5,
                "macro_f1_mean": round(float(mh_cv[a].mean() - mh_cv[b].mean()), 4),
                "macro_f1_std": np.nan, "bal_acc_mean": np.nan, "bal_acc_std": np.nan, "min_recall_mean": np.nan, "min_recall_std": np.nan,
                "test_name": "Wilcoxon_SignedRank",
                "statistic": round(float(w_stat), 4),
                "p_value": float(w_p),
                "notes": f"delta_mean={mh_cv[a].mean() - mh_cv[b].mean():+.4f} (n=5 folds)",
            }
        )

    # 3. Exact McNemar Tests on OOF / Held-out Test Predictions
    oof = np.load(PREDICTIONS_DIR / "mhealth_5fold_oof.npz")
    for a, b in [("ExtraTrees", "HybridCNNCfC"), ("ExtraTrees", "LinearSVC"), ("HybridCNNCfC", "CausalLSTM")]:
        n01, n10, chi2_cc, p_val = _mcnemar_exact(oof["y_true"], oof[a], oof[b])
        stat_rows.append(
            {
                "section": "Hypothesis_Test",
                "experiment": "mHealth_5Fold_OOF",
                "dataset": "mHealth",
                "comparison": f"{a} vs {b}",
                "n_runs": int(len(oof["y_true"])),
                "macro_f1_mean": np.nan, "macro_f1_std": np.nan, "bal_acc_mean": np.nan, "bal_acc_std": np.nan, "min_recall_mean": np.nan, "min_recall_std": np.nan,
                "test_name": "McNemar_Exact",
                "statistic": round(chi2_cc, 4),
                "p_value": p_val,
                "notes": f"discordant (A_wrong_B_right={n01}, A_right_B_wrong={n10})",
            }
        )

    uci_p = np.load(PREDICTIONS_DIR / "uci_har_seed42_preds.npz")
    for a, b in [("HybridCNNCfC", "BiLSTM"), ("HybridCNNCfC", "ExtraTrees"), ("LinearSVC_561", "HybridCNNCfC")]:
        n01, n10, chi2_cc, p_val = _mcnemar_exact(uci_p["y_true"], uci_p[a], uci_p[b])
        stat_rows.append(
            {
                "section": "Hypothesis_Test",
                "experiment": "UCI_HAR_Test_Seed42",
                "dataset": "UCI_HAR",
                "comparison": f"{a} vs {b}",
                "n_runs": int(len(uci_p["y_true"])),
                "macro_f1_mean": np.nan, "macro_f1_std": np.nan, "bal_acc_mean": np.nan, "bal_acc_std": np.nan, "min_recall_mean": np.nan, "min_recall_std": np.nan,
                "test_name": "McNemar_Exact",
                "statistic": round(chi2_cc, 4),
                "p_value": p_val,
                "notes": f"discordant (A_wrong_B_right={n01}, A_right_B_wrong={n10})",
            }
        )

    p2_p = np.load(PREDICTIONS_DIR / "pamap2_seed42_preds.npz")
    for a, b in [("RandomForest_28HR", "HybridCNNCfC_28HR"), ("HybridCNNCfC_28HR", "HybridCNNCfC_27"), ("RandomForest_28HR", "HybridCNNCfC_27")]:
        n01, n10, chi2_cc, p_val = _mcnemar_exact(p2_p["y_true"], p2_p[a], p2_p[b])
        stat_rows.append(
            {
                "section": "Hypothesis_Test",
                "experiment": "PAMAP2_Test_Seed42",
                "dataset": "PAMAP2_Protocol",
                "comparison": f"{a} vs {b}",
                "n_runs": int(len(p2_p["y_true"])),
                "macro_f1_mean": np.nan, "macro_f1_std": np.nan, "bal_acc_mean": np.nan, "bal_acc_std": np.nan, "min_recall_mean": np.nan, "min_recall_std": np.nan,
                "test_name": "McNemar_Exact",
                "statistic": round(chi2_cc, 4),
                "p_value": p_val,
                "notes": f"discordant (A_wrong_B_right={n01}, A_right_B_wrong={n10})",
            }
        )

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(STATS_CSV, index=False)
    print(f"\nSaved {STATS_CSV} ({len(df_stats)} rows):")
    print(df_stats[["section", "dataset", "comparison", "n_runs", "test_name", "statistic", "p_value", "notes"]].to_string(index=False))

    # Plot robustness figure
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2))

    # Left: mHealth 5-Fold GroupKFold
    ax0 = axes[0]
    mh_df = df[df["experiment"] == "mHealth_5Fold_GroupKFold"]
    order_mh = ["ExtraTrees", "LinearSVC", "HybridCNNCfC", "CausalLSTM"]
    sns.boxplot(data=mh_df, x="model", y="macro_f1", order=order_mh, ax=ax0, color="#a8dadc", width=0.5)
    sns.stripplot(data=mh_df, x="model", y="macro_f1", order=order_mh, ax=ax0, color="#1d3557", size=7, jitter=False)
    ax0.set_title(f"mHealth 5-Fold Subject GroupKFold (10 Subjects)\nFriedman chi2={fr_stat:.2f}, p={fr_p:.4f}", fontweight="bold", pad=10)
    ax0.set_xlabel("Model (Single-Source effective_number)")
    ax0.set_ylabel("Held-Out Fold Test Macro-F1")
    ax0.set_ylim(0.45, 1.04)
    ax0.grid(axis="y", linestyle="--", alpha=0.45)

    # Right: Multi-seed stability (UCI HAR & PAMAP2)
    ax1 = axes[1]
    ms_df = df[df["experiment"] == "MultiSeed_Stability"].copy()
    ms_df["Label"] = ms_df["dataset"].str.replace("_Protocol", "") + "\n" + ms_df["model"]
    agg = ms_df.groupby("Label", sort=False)["macro_f1"].agg(["mean", "std"]).reset_index()
    colors = ["#457b9d" if "UCI_HAR" in lbl else "#e07a5f" for lbl in agg["Label"]]
    bars = ax1.bar(agg["Label"], agg["mean"], yerr=agg["std"], capsize=5, color=colors, edgecolor="black", linewidth=0.7)
    ax1.set_title("Multi-Seed Stability (Seeds: 42, 123, 2026 — Mean ± Std)", fontweight="bold", pad=10)
    ax1.set_ylabel("Test Macro-F1")
    ax1.set_ylim(0.55, 1.04)
    ax1.tick_params(axis="x", rotation=20)
    for lbl in ax1.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    for b, m, s in zip(bars, agg["mean"], agg["std"]):
        ax1.annotate(f"{m:.3f}±{s:.3f}", (b.get_x() + b.get_width() / 2.0, m + s + 0.012), ha="center", va="bottom", fontsize=8)

    fig.suptitle("Statistical Robustness: Subject GroupKFold & Multi-Seed Reproducibility", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_fig = FIGURES_DIR / "robustness_cv_and_seeds.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Robustness CV & Multi-Seed Validator")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    configure_runtime()
    set_seed(RANDOM_SEED, num_threads=4)
    existing_keys = _load_existing_keys() if args.skip_existing else set()

    run_mhealth_5fold(existing_keys)
    run_multiseed_stability(existing_keys)
    compute_statistical_tests_and_plot()
    plt.close("all")


if __name__ == "__main__":
    main()
