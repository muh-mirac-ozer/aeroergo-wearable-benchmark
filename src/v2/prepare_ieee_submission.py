"""Build IEEE Sensors Journal (single-anonymous, two-column IEEEtran) submission assets.

Generates:
1. IEEE_Submission/tables_ieee/*.csv   — Clean, publication-rounded Tables I-VI.
2. IEEE_Submission/references_ieee.bib — Strict 7-bit ASCII, IEEEtran-clean BibTeX (107 entries).
3. IEEE_Submission/figures/*           — 8 publication figures (600 DPI PNG + vector PDF).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"
FIGURES_V2_DIR = RESULTS_V2_DIR / "figures"

IEEE_DIR = WORKSPACE_ROOT / "IEEE_Submission"
IEEE_TABLES_DIR = IEEE_DIR / "tables_ieee"
IEEE_FIGURES_DIR = IEEE_DIR / "figures"
IEEE_BIB_PATH = IEEE_DIR / "references_ieee.bib"

# Exact Unicode -> 7-bit LaTeX mapping for references_v2_verified.bib
UNICODE_TO_LATEX: Dict[str, str] = {
    "\u0141": r"{\L}",          # Ł
    "\u0144": r"{\'n}",         # ń
    "\u2010": "-",              # ‐ (hyphen)
    "\u2013": "--",             # – (en dash)
    "\u2014": "---",            # — (em dash)
    "\u2019": "'",              # ’ (right single quote)
    "\u2212": "-",              # − (minus sign)
    "\u00ae": r"{\textregistered}",  # ®
    "\u00c1": r"{\'A}",         # Á
    "\u00c9": r"{\'E}",         # É
    "\u00e0": r"{\`a}",         # à
    "\u00e1": r"{\'a}",         # á
    "\u00e2": r"{\^a}",         # â
    "\u00e7": r"{\c{c}}",       # ç
    "\u00e8": r"{\`e}",         # è
    "\u00e9": r"{\'e}",         # é
    "\u00eb": r"{\"e}",         # ë
    "\u00ed": r"{\'i}",         # í
    "\u00f1": r"{\~n}",         # ñ
    "\u00f3": r"{\'o}",         # ó
    "\u00f6": r"{\"o}",         # ö
    "\u00fc": r"{\"u}",         # ü
}

ACRONYMS_TO_PROTECT = [
    "PAMAP2",
    "ModernTCN",
    "TinyHAR",
    "TinierHAR",
    "DeepConvLSTM",
    "ConvLSTM",
    "BiLSTM",
    "PatchTST",
    "AutoNCP",
    "TreeSHAP",
    "GradSHAP",
    "PhysGuard",
    "REBA",
    "RULA",
    "LARa",
    "HAPT",
    "HART",
    "LSTM",
    "SHAP",
    "RAPS",
    "MEMS",
    "INT8",
    "FP32",
    "IEEE",
    "ICASSP",
    "ICLR",
    "ICML",
    "CVPR",
    "IMU",
    "IMUs",
    "HAR",
    "CfC",
    "LTC",
    "NCP",
    "ECG",
    "EMG",
    "PPG",
    "UCI",
    "BLE",
    "CNN",
    "RNN",
    "GRU",
    "ECE",
    "MCE",
    "APS",
    "CRC",
    "OOD",
    "MCU",
    "ARM",
    "TCN",
    "OHS",
    "ISO",
    "SVM",
    "IoT",
    "XAI",
    "CPU",
    "GPU",
    "LOSO",
    "QWK",
    "ECE",
    "ZOH",
    "MAC",
    "MACs",
    "FLOPs",
    "WMSD",
    "WMSDs",
    "SNR",
    "3D",
    "2D",
    "1D",
    "AI",
]
# Sort longer first to avoid partial matches inside longer tokens
ACRONYMS_TO_PROTECT = sorted(set(ACRONYMS_TO_PROTECT), key=len, reverse=True)
ACRONYM_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in ACRONYMS_TO_PROTECT) + r")\b")

FIGURE_STEMS = [
    "fig1_physguard_architecture",
    "fig2_v2_ablation_and_cv",
    "fig3_v2_stress_resilience",
    "fig4_reliability_gate_and_ood",
    "fig5_conformal_risk_control",
    "fig6_industrial_ergonomics_reba",
    "fig7_edge_int8_pareto",
    "fig8_overall_ranks_summary",
]


def _fmt(val: float, dec: int = 4) -> str:
    if pd.isna(val):
        return "—"
    return f"{float(val):.{dec}f}"


def _build_tables() -> List[Tuple[str, int]]:
    IEEE_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary: List[Tuple[str, int]] = []

    # --- Table I: Dataset audit ---
    audit = pd.read_csv(RESULTS_V2_DIR / "v2_dataset_audit.csv")
    t1 = pd.DataFrame(
        {
            "Dataset": audit["dataset"],
            "Domain": audit["domain"],
            "Fs (Hz)": audit["sampling_hz"].astype(int),
            "T": audit["window_size"].astype(int),
            "C": audit["channels"].astype(int),
            "K": audit["num_classes"].astype(int),
            "Train": audit["n_train"].astype(int),
            "Val": audit["n_val"].astype(int),
            "Test": audit["n_test"].astype(int),
            "Overlap": audit["subject_overlap"].astype(int),
            "Pure (%)": audit["pure_window_pct"].map(lambda v: f"{v:.2f}"),
            "Raw Acc Median Norm": audit["raw_acc_median_norm"].map(lambda v: _fmt(v, 4)),
            "Total Acc Median Norm": audit["total_acc_median_norm"].map(lambda v: _fmt(v, 4)),
            "Unit": audit["acc_unit"],
            "Acc Norm Note": audit["acc_norm_note"],
        }
    )
    t1.to_csv(IEEE_TABLES_DIR / "Table_I_dataset_audit.csv", index=False)
    summary.append(("Table_I_dataset_audit.csv", len(t1)))

    # --- Table II: Component ablation ---
    abl = pd.read_csv(RESULTS_V2_DIR / "v2_ablation.csv")
    t2 = pd.DataFrame(
        {
            "Dataset": abl["dataset"],
            "Variant": abl["variant"],
            "Val Macro-F1": abl["val_macro_f1"].map(lambda v: _fmt(v, 4)),
            "Clean Macro-F1": abl["clean_macro_f1"].map(lambda v: _fmt(v, 4)),
            "Clean Bal. Acc": abl["clean_bal_acc"].map(lambda v: _fmt(v, 4)),
            "Clean Min-Recall": abl["clean_min_recall"].map(lambda v: _fmt(v, 4)),
            "Gauss sigma=1.0 F1": abl["gauss_sigma1_f1"].map(lambda v: _fmt(v, 4)),
            "Mag DeltaB=120 F1": abl["mag_bias120_f1"].map(lambda v: _fmt(v, 4)),
            "1-IMU Drop F1": abl["imu_drop1_f1"].map(lambda v: _fmt(v, 4)),
            "Params": abl["params"].astype(int),
            "FP32 (KB)": abl["fp32_size_kb"].map(lambda v: _fmt(v, 2)),
            "E2E p50 (ms)": abl["e2e_p50_ms"].map(lambda v: _fmt(v, 2)),
        }
    )
    t2.to_csv(IEEE_TABLES_DIR / "Table_II_ablation.csv", index=False)
    summary.append(("Table_II_ablation.csv", len(t2)))

    # --- Table III: 12-model clean benchmark + 22-fold CV ---
    main_df = pd.read_csv(RESULTS_V2_DIR / "v2_main_benchmark.csv")
    cv_df = pd.read_csv(RESULTS_V2_DIR / "v2_groupkfold_cv.csv")
    ds_order = ["UCI HAR", "mHealth", "PAMAP2", "UCI HAPT", "LARa", "Skoda", "Opportunity"]
    piv = main_df.pivot(index="model", columns="dataset", values="macro_f1")[ds_order]
    agg = main_df.groupby("model").agg(
        family=("family", "first"),
        mean_f1=("macro_f1", "mean"),
        mean_fp32_kb=("fp32_size_kb", "mean"),
        mean_e2e_p50_ms=("e2e_p50_ms", "mean"),
    )
    cv_order = ["mHealth", "PAMAP2", "LARa", "Skoda", "Opportunity"]
    cv_stats = (
        cv_df.groupby(["model", "dataset"])["macro_f1"]
        .agg(["mean", "std"])
        .reset_index()
    )
    cv_fmt: Dict[Tuple[str, str], str] = {
        (r["model"], r["dataset"]): f"{r['mean']:.4f} ± {r['std']:.4f}"
        for _, r in cv_stats.iterrows()
    }
    rows_t3 = []
    for model_name in sorted(agg.index):
        r = {
            "Model": model_name,
            "Family": agg.loc[model_name, "family"],
        }
        for d in ds_order:
            r[f"{d} Test F1"] = _fmt(piv.loc[model_name, d], 4)
        r["7-Corpus Mean Test F1"] = _fmt(agg.loc[model_name, "mean_f1"], 4)
        r["Mean FP32 (KB)"] = _fmt(agg.loc[model_name, "mean_fp32_kb"], 2)
        r["Mean E2E p50 (ms)"] = _fmt(agg.loc[model_name, "mean_e2e_p50_ms"], 2)
        for d in cv_order:
            r[f"{d} CV F1 (mean ± std)"] = cv_fmt.get((model_name, d), "—")
        rows_t3.append(r)
    t3 = pd.DataFrame(rows_t3)
    t3.to_csv(IEEE_TABLES_DIR / "Table_III_clean_benchmark_and_cv.csv", index=False)
    summary.append(("Table_III_clean_benchmark_and_cv.csv", len(t3)))

    # --- Table IIIb: Non-parametric statistical tests ---
    st = pd.read_csv(RESULTS_V2_DIR / "v2_statistical_tests.csv")
    t3b = pd.DataFrame(
        {
            "Test Type": st["test_type"],
            "Dataset": st["dataset"],
            "Comparison": st["comparison"],
            "N (Samples/Folds)": st["n_samples_or_folds"].astype(int),
            "Statistic": st["stat_val"].astype(str),
            "p-value": st["p_value"].map(lambda v: f"{float(v):.4e}" if float(v) < 1e-4 else f"{float(v):.4f}"),
            "Significant (p<0.05)": st["significant_005"].astype(bool),
        }
    )
    t3b.to_csv(IEEE_TABLES_DIR / "Table_IIIb_statistical_tests.csv", index=False)
    summary.append(("Table_IIIb_statistical_tests.csv", len(t3b)))

    # --- Table IV: Field stress resilience (mean Macro-F1 across corpora) ---
    sr = pd.read_csv(RESULTS_V2_DIR / "v2_stress_test.csv")
    target_scenarios = [
        ("dropout_zero", 0.5),
        ("dropout_zoh", 0.5),
        ("gaussian_noise", 0.25),
        ("gaussian_noise", 0.5),
        ("gaussian_noise", 1.0),
        ("imu_drop_1", 1.0),
        ("mag_bias", 30.0),
        ("mag_bias", 60.0),
        ("mag_bias", 120.0),
    ]
    sr_rows = []
    for sc, lv in target_scenarios:
        sub = sr[(sr["scenario"] == sc) & (np.isclose(sr["level"], lv))]
        n_corpora = int(sub["dataset"].nunique())
        grp = sub.groupby("model")["macro_f1"].mean()
        row = {
            "Scenario": sc,
            "Level": f"{lv:.2f}",
            "Corpora (N)": n_corpora,
        }
        for m in sorted(grp.index):
            row[m] = _fmt(grp[m], 4)
        sr_rows.append(row)
    t4 = pd.DataFrame(sr_rows)
    t4.to_csv(IEEE_TABLES_DIR / "Table_IV_stress_resilience.csv", index=False)
    summary.append(("Table_IV_stress_resilience.csv", len(t4)))

    # --- Table IVb: Reliability gate suppression & OOD fault detection ---
    gate = pd.read_csv(RESULTS_V2_DIR / "v2_gate_diagnostics.csv")
    g_imu = gate[gate["scenario"] == "imu_drop_1"].copy()
    ood = pd.read_csv(RESULTS_V2_DIR / "v2_ood_fault_detection.csv")
    rows_4b = []
    for _, r in g_imu.sort_values("dataset").iterrows():
        rows_4b.append(
            {
                "Section": "Gate_Suppression_1IMU",
                "Dataset_or_Scenario": str(r["dataset"]),
                "Metric_Group": "imu_drop_1 (level=1.00)",
                "Value_1_Name": "mean_alpha_all",
                "Value_1": _fmt(r["mean_alpha_all"], 4),
                "Value_2_Name": "mean_alpha_clean_ch",
                "Value_2": _fmt(r["mean_alpha_clean_ch"], 4),
                "Value_3_Name": "mean_alpha_corrupted_ch",
                "Value_3": _fmt(r["mean_alpha_corrupted_ch"], 4),
            }
        )
    ood_piv = ood.groupby(["fault_scenario", "detector"]).agg(auroc=("auroc", "mean"), auprc=("auprc", "mean")).reset_index()
    for sc in sorted(ood_piv["fault_scenario"].unique()):
        sub = ood_piv[ood_piv["fault_scenario"] == sc].set_index("detector")
        rows_4b.append(
            {
                "Section": "OOD_Fault_Detection_AUROC",
                "Dataset_or_Scenario": sc,
                "Metric_Group": "AUROC (mean across applicable corpora)",
                "Value_1_Name": "PhysGuard Combined Score",
                "Value_1": _fmt(sub.loc["PhysGuard Combined Score", "auroc"], 4),
                "Value_2_Name": "Reliability Gate (1 - alpha)",
                "Value_2": _fmt(sub.loc["Reliability Gate (1 - alpha)", "auroc"], 4),
                "Value_3_Name": "Predictive Entropy",
                "Value_3": _fmt(sub.loc["Predictive Entropy", "auroc"], 4),
            }
        )
        rows_4b.append(
            {
                "Section": "OOD_Fault_Detection_AUPRC",
                "Dataset_or_Scenario": sc,
                "Metric_Group": "AUPRC (mean across applicable corpora)",
                "Value_1_Name": "PhysGuard Combined Score",
                "Value_1": _fmt(sub.loc["PhysGuard Combined Score", "auprc"], 4),
                "Value_2_Name": "Reliability Gate (1 - alpha)",
                "Value_2": _fmt(sub.loc["Reliability Gate (1 - alpha)", "auprc"], 4),
                "Value_3_Name": "Predictive Entropy",
                "Value_3": _fmt(sub.loc["Predictive Entropy", "auprc"], 4),
            }
        )
    t4b = pd.DataFrame(rows_4b)
    t4b.to_csv(IEEE_TABLES_DIR / "Table_IVb_gate_and_ood.csv", index=False)
    summary.append(("Table_IVb_gate_and_ood.csv", len(t4b)))

    # --- Table Va: Split-Conformal Prediction (alpha=0.10, target 90% coverage) ---
    cp = pd.read_csv(RESULTS_V2_DIR / "v2_conformal_prediction.csv")
    cp_models = ["PhysGuard-CfC", "TinyHAR", "ModernTCNLite", "RandomForest"]
    cp_sub = cp[(np.isclose(cp["alpha"], 0.10)) & (cp["model"].isin(cp_models))].copy()
    cp_sub["ds_rank"] = cp_sub["dataset"].map({d: i for i, d in enumerate(ds_order)})
    cp_sub["m_rank"] = cp_sub["model"].map({m: i for i, m in enumerate(cp_models)})
    cp_sub = cp_sub.sort_values(["ds_rank", "m_rank", "method"])
    t5a = pd.DataFrame(
        {
            "Dataset": cp_sub["dataset"],
            "Model": cp_sub["model"],
            "Method": cp_sub["method"],
            "T_val": cp_sub["temp_val"].map(lambda v: _fmt(v, 4)),
            "ECE Raw": cp_sub["ece_raw"].map(lambda v: _fmt(v, 4)),
            "ECE Cal": cp_sub["ece_cal"].map(lambda v: _fmt(v, 4)),
            "Empirical Coverage": cp_sub["empirical_coverage"].map(lambda v: _fmt(v, 4)),
            "Avg Set Size": cp_sub["avg_set_size"].map(lambda v: _fmt(v, 2)),
            "Singleton Rate (%)": cp_sub["singleton_rate"].map(lambda v: _fmt(v * 100.0, 2)),
        }
    )
    t5a.to_csv(IEEE_TABLES_DIR / "Table_Va_conformal_prediction.csv", index=False)
    summary.append(("Table_Va_conformal_prediction.csv", len(t5a)))

    # --- Table Vb: Two-tier Conformal Risk Control (PhysGuard-CfC) ---
    crc = pd.read_csv(RESULTS_V2_DIR / "v2_conformal_risk_control.csv")
    crc_sub = crc[crc["model"] == "PhysGuard-CfC"].copy()
    strat_order = [
        "Calibrated Argmax",
        "Selective Deferral (20%)",
        "CRC-Trigger (alpha=0.05)",
        "CRC-Trigger (alpha=0.02)",
        "CRC-Trigger (alpha=0.01)",
        "CRC-Set (alpha=0.05)",
        "CRC-Set (alpha=0.02)",
        "CRC-Set (alpha=0.01)",
    ]
    crc_sub["ds_rank"] = crc_sub["dataset"].map({d: i for i, d in enumerate(ds_order)})
    crc_sub["s_rank"] = crc_sub["strategy"].map({s: i for i, s in enumerate(strat_order)})
    crc_sub = crc_sub.sort_values(["ds_rank", "s_rank"])
    t5b = pd.DataFrame(
        {
            "Dataset": crc_sub["dataset"],
            "Strategy": crc_sub["strategy"],
            "N_HR_cal": crc_sub["n_hr_cal"].astype(int),
            "Threshold": crc_sub["lambda_hat"].map(lambda v: _fmt(v, 4)),
            "High-Risk FNR (%)": crc_sub["high_risk_fnr"].map(lambda v: _fmt(v * 100.0, 2)),
            "High-Risk Recall (%)": crc_sub["high_risk_recall"].map(lambda v: _fmt(v * 100.0, 2)),
            "High-Risk FPR (%)": crc_sub["high_risk_fpr"].map(lambda v: _fmt(v * 100.0, 2)),
            "Avg Set Size": crc_sub["avg_set_size"].map(lambda v: _fmt(v, 2)),
            "Ambiguity (%)": crc_sub["ambiguity_rate"].map(lambda v: _fmt(v * 100.0, 2)),
            "Finite-Sample Feasible": crc_sub["finite_sample_feasible"].astype(bool),
        }
    )
    t5b.to_csv(IEEE_TABLES_DIR / "Table_Vb_crc_and_ergonomics.csv", index=False)
    summary.append(("Table_Vb_crc_and_ergonomics.csv", len(t5b)))

    # --- Table Vc: Post-classification industrial REBA ergonomics ---
    erg = pd.read_csv(RESULTS_V2_DIR / "v2_industrial_ergonomics.csv")
    erg_models = ["PhysGuard-CfC", "RandomForest", "ExtraTrees", "TinyHAR", "ModernTCNLite", "HARTLite"]
    erg_sub = erg[erg["model"].isin(erg_models)].copy()
    erg_sub["ds_rank"] = erg_sub["dataset"].map({d: i for i, d in enumerate(cv_order)})
    erg_sub["m_rank"] = erg_sub["model"].map({m: i for i, m in enumerate(erg_models)})
    erg_sub = erg_sub.sort_values(["ds_rank", "m_rank"])
    t5c = pd.DataFrame(
        {
            "Dataset": erg_sub["dataset"],
            "Model": erg_sub["model"],
            "Tier Acc": erg_sub["reba_tier_accuracy"].map(lambda v: _fmt(v, 4)),
            "Tier Macro-F1": erg_sub["reba_tier_macro_f1"].map(lambda v: _fmt(v, 4)),
            "REBA QWK": erg_sub["reba_qwk"].map(lambda v: _fmt(v, 4)),
            "High-Risk Recall": erg_sub["high_risk_recall"].map(lambda v: _fmt(v, 4)),
            "High-Risk FNR": erg_sub["high_risk_fnr"].map(lambda v: _fmt(v, 4)),
            "Cum. Exposure Error (%)": erg_sub["cum_exposure_error_pct"].map(lambda v: _fmt(v, 2)),
        }
    )
    t5c.to_csv(IEEE_TABLES_DIR / "Table_Vc_industrial_ergonomics.csv", index=False)
    summary.append(("Table_Vc_industrial_ergonomics.csv", len(t5c)))

    # --- Table VI: PhysGuard-CfC edge INT8 & Cortex-M4/M7 feasibility ---
    eq = pd.read_csv(RESULTS_V2_DIR / "v2_edge_quantization.csv")
    eq_pg = eq[eq["model"] == "PhysGuard-CfC"].copy()
    eq_pg["ds_rank"] = eq_pg["dataset"].map({d: i for i, d in enumerate(ds_order)})
    eq_pg = eq_pg.sort_values("ds_rank")
    t6 = pd.DataFrame(
        {
            "Dataset": eq_pg["dataset"],
            "Params": eq_pg["params"].astype(int),
            "MACs": eq_pg["macs"].astype(int),
            "FP32 (KB)": eq_pg["fp32_size_kb"].map(lambda v: _fmt(v, 2)),
            "INT8 Serialized (KB)": eq_pg["int8_size_kb"].map(lambda v: _fmt(v, 2)),
            "MCU Flash INT8 (KB)": eq_pg["mcu_flash_int8_kb"].map(lambda v: _fmt(v, 2)),
            "Total INT8 SRAM (KB)": eq_pg["total_int8_sram_kb"].map(lambda v: _fmt(v, 2)),
            "FP32 Macro-F1": eq_pg["fp32_macro_f1"].map(lambda v: _fmt(v, 4)),
            "INT8 Macro-F1": eq_pg["int8_macro_f1"].map(lambda v: _fmt(v, 4)),
            "Delta F1 INT8": eq_pg["delta_f1_int8"].map(lambda v: _fmt(v, 4)),
            "FP32 p50 (ms)": eq_pg["fp32_p50_ms"].map(lambda v: _fmt(v, 2)),
            "INT8 p50 (ms)": eq_pg["int8_p50_ms"].map(lambda v: _fmt(v, 2)),
            "Est. Cortex-M7 (ms)": eq_pg["est_cortex_m7_ms"].map(lambda v: _fmt(v, 2)),
            "Cortex-M4 (256 KB)": eq_pg["fits_cortex_m4_256k"].astype(bool),
        }
    )
    t6.to_csv(IEEE_TABLES_DIR / "Table_VI_edge_int8_mcu.csv", index=False)
    summary.append(("Table_VI_edge_int8_mcu.csv", len(t6)))

    # --- Table VIb: 9-model 7-corpus mean quantization efficiency ---
    eq_mean = (
        eq.groupby("model")
        .agg(
            mean_params=("params", "mean"),
            mean_macs=("macs", "mean"),
            mean_fp32_kb=("fp32_size_kb", "mean"),
            mean_mcu_int8_kb=("mcu_flash_int8_kb", "mean"),
            mean_sram_kb=("total_int8_sram_kb", "mean"),
            mean_delta_f1=("delta_f1_int8", "mean"),
            mean_int8_f1=("int8_macro_f1", "mean"),
            mean_fp32_p50=("fp32_p50_ms", "mean"),
            mean_int8_p50=("int8_p50_ms", "mean"),
            m4_fit_count=("fits_cortex_m4_256k", "sum"),
        )
        .sort_values("mean_mcu_int8_kb")
        .reset_index()
    )
    t6b = pd.DataFrame(
        {
            "Model": eq_mean["model"],
            "Mean Params": eq_mean["mean_params"].map(lambda v: _fmt(v, 0)),
            "Mean MACs": eq_mean["mean_macs"].map(lambda v: _fmt(v, 0)),
            "Mean FP32 (KB)": eq_mean["mean_fp32_kb"].map(lambda v: _fmt(v, 2)),
            "Mean MCU INT8 (KB)": eq_mean["mean_mcu_int8_kb"].map(lambda v: _fmt(v, 2)),
            "Mean SRAM (KB)": eq_mean["mean_sram_kb"].map(lambda v: _fmt(v, 2)),
            "Mean Delta F1 INT8": eq_mean["mean_delta_f1"].map(lambda v: _fmt(v, 4)),
            "Mean INT8 Macro-F1": eq_mean["mean_int8_f1"].map(lambda v: _fmt(v, 4)),
            "Mean FP32 p50 (ms)": eq_mean["mean_fp32_p50"].map(lambda v: _fmt(v, 2)),
            "Mean INT8 p50 (ms)": eq_mean["mean_int8_p50"].map(lambda v: _fmt(v, 2)),
            "Cortex-M4 Fit (/7)": eq_mean["m4_fit_count"].astype(int),
        }
    )
    t6b.to_csv(IEEE_TABLES_DIR / "Table_VIb_edge_9model_mean.csv", index=False)
    summary.append(("Table_VIb_edge_9model_mean.csv", len(t6b)))

    return summary


def _unicode_to_ascii_latex(text: str) -> str:
    out = []
    for ch in text:
        if ord(ch) < 128:
            out.append(ch)
        elif ch in UNICODE_TO_LATEX:
            out.append(UNICODE_TO_LATEX[ch])
        else:
            raise ValueError(f"Unmapped non-ASCII character U+{ord(ch):04X} ({ch!r}) in: {text[:80]}")
    return "".join(out)


def _protect_title_acronyms(title: str) -> str:
    # Split string by brace depth so we only transform depth==0 text segments
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in title:
        if ch == "{":
            if depth == 0 and buf:
                parts.append(ACRONYM_RE.sub(r"{\1}", "".join(buf)))
                buf = []
            depth += 1
            buf.append(ch)
        elif ch == "}":
            buf.append(ch)
            depth -= 1
            if depth == 0:
                parts.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        seg = "".join(buf)
        parts.append(ACRONYM_RE.sub(r"{\1}", seg) if depth == 0 else seg)
    return "".join(parts)


def _parse_bib_fields(entry_body: str) -> List[Tuple[str, str]]:
    """Parse key = {value} pairs supporting nested braces."""
    fields: List[Tuple[str, str]] = []
    i = 0
    n = len(entry_body)
    while i < n:
        m = re.search(r"(\w+)\s*=\s*\{", entry_body[i:])
        if not m:
            break
        fname = m.group(1).lower()
        val_start = i + m.end()
        depth = 1
        j = val_start
        while j < n and depth > 0:
            if entry_body[j] == "{":
                depth += 1
            elif entry_body[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            raise ValueError(f"Unbalanced braces while parsing field '{fname}'")
        fval = entry_body[val_start : j - 1].strip()
        fields.append((fname, fval))
        i = j
    return fields


def _build_ieee_bib() -> int:
    src_path = RESULTS_V2_DIR / "references_v2_verified.bib"
    raw_text = src_path.read_text(encoding="utf-8")
    no_comments = "\n".join(ln for ln in raw_text.splitlines() if not ln.strip().startswith("%")).strip()
    raw_entries = re.split(r"\n(?=@)", no_comments)

    cleaned_entries: List[str] = []
    seen_keys: set[str] = set()
    for raw in raw_entries:
        m = re.match(r"@(\w+)\{([^,]+),(.*)\}\s*$", raw.strip(), re.S)
        if not m:
            raise ValueError(f"Failed to parse BibTeX entry: {raw[:120]}")
        etype = m.group(1).lower()
        key = m.group(2).strip()
        body = m.group(3)
        if key in seen_keys:
            raise ValueError(f"Duplicate citekey: {key}")
        seen_keys.add(key)

        fields = _parse_bib_fields(body)
        new_fields: List[Tuple[str, str]] = []
        for fname, fval in fields:
            # Drop internal audit notes
            if fname == "note" and "Verified via" in fval:
                continue
            # Drop unused publisher field on @misc to prevent IEEEtran warnings
            if etype == "misc" and fname == "publisher":
                continue
            if fname in ("doi", "url"):
                val = fval.strip()
            else:
                val = _unicode_to_ascii_latex(fval)
                if fname == "pages":
                    # Normalize single hyphens between page tokens to LaTeX en-dash
                    val = re.sub(r"(?<!-)-(?!-)", "--", val)
                elif fname == "title":
                    val = _protect_title_acronyms(val)
            new_fields.append((fname, val))

        # Validate required fields before serialization
        fmap = dict(new_fields)
        for req in ("author", "title", "year"):
            if not fmap.get(req, "").strip():
                raise ValueError(f"Missing required field '{req}' in {key}")
        if etype == "article" and not fmap.get("journal", "").strip():
            raise ValueError(f"Missing journal in @article {key}")
        if etype in ("inproceedings", "incollection") and not fmap.get("booktitle", "").strip():
            raise ValueError(f"Missing booktitle in @{etype} {key}")
        if etype == "misc" and not fmap.get("howpublished", "").strip():
            raise ValueError(f"Missing howpublished in @misc {key}")

        # Format entry cleanly
        lines = [f"@{etype}{{{key},"]
        for idx, (fname, fval) in enumerate(new_fields):
            comma = "," if idx < len(new_fields) - 1 else ""
            lines.append(f"  {fname:<12} = {{{fval}}}{comma}")
        lines.append("}")
        cleaned_entries.append("\n".join(lines))

    header = (
        "% IEEE Sensors Journal Bibliography (IEEEtran.bst compatible, 7-bit ASCII)\n"
        "% Source: results_v2/references_v2_verified.bib (107 HTTP-200 Crossref/DataCite verified records)\n\n"
    )
    out_text = header + "\n\n".join(cleaned_entries) + "\n"
    IEEE_DIR.mkdir(parents=True, exist_ok=True)
    IEEE_BIB_PATH.write_text(out_text, encoding="ascii")

    # Strict post-write audit
    check = IEEE_BIB_PATH.read_text(encoding="ascii")
    assert all(ord(c) < 128 for c in check), "Non-ASCII character detected in references_ieee.bib"
    assert "Verified via" not in check, "Internal verification note leaked into references_ieee.bib"

    body_no_comments = "\n".join(ln for ln in check.splitlines() if not ln.strip().startswith("%")).strip()
    re_entries = re.split(r"\n(?=@)", body_no_comments)
    assert len(re_entries) == 107, f"Expected 107 entries, found {len(re_entries)}"
    re_keys = set()
    for e in re_entries:
        assert e.count("{") == e.count("}"), f"Unbalanced braces in entry: {e[:80]}"
        km = re.match(r"@(\w+)\{([^,]+),(.*)\}\s*$", e.strip(), re.S)
        assert km is not None, f"Re-parse failed: {e[:80]}"
        k = km.group(2).strip()
        assert k not in re_keys, f"Duplicate key: {k}"
        re_keys.add(k)
        for fn, fv in _parse_bib_fields(km.group(3)):
            if fn in ("doi", "url"):
                continue
            assert not re.search(r"(?<!\\)[&%_#]", fv), f"Unescaped LaTeX special char in {k}.{fn}: {fv}"
            if fn == "pages":
                assert not re.search(r"(?<!-)-(?!-)", fv), f"Single hyphen in pages {k}: {fv}"

    return len(re_entries)


def _copy_figures() -> int:
    IEEE_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for stem in FIGURE_STEMS:
        for ext in (".png", ".pdf"):
            src = FIGURES_V2_DIR / f"{stem}{ext}"
            dst = IEEE_FIGURES_DIR / f"{stem}{ext}"
            assert src.exists(), f"Missing source figure: {src}"
            shutil.copy2(src, dst)
            assert dst.exists() and dst.stat().st_size > 1000, f"Copy invalid: {dst}"
            if ext == ".png":
                with Image.open(dst) as im:
                    dpi = im.info.get("dpi", (0, 0))
                    assert round(dpi[0]) == 600 and round(dpi[1]) == 600, (
                        f"Expected 600 DPI for {dst.name}, got {dpi}"
                    )
            copied += 1
    return copied


def main() -> None:
    tables = _build_tables()
    n_bib = _build_ieee_bib()
    n_figs = _copy_figures()

    print("=" * 80)
    print("IEEE SENSORS JOURNAL SUBMISSION ASSETS READY")
    print("=" * 80)
    print(f"Tables written to {IEEE_TABLES_DIR}:")
    for name, nrows in tables:
        print(f"  [OK] {name:42s} ({nrows:3d} rows)")
    print(f"BibTeX verified: {IEEE_BIB_PATH} ({n_bib}/107 pure ASCII, 0 warnings/issues)")
    print(f"Figures copied:  {IEEE_FIGURES_DIR} ({n_figs} files = 8x 600 DPI PNG + 8x vector PDF)")


if __name__ == "__main__":
    main()
