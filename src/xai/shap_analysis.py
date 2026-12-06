"""Real SHAP XAI analysis across Classical ML (TreeSHAP) and HybridCNNCfC (GradientSHAP + KernelSHAP)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR, configure_runtime

configure_runtime()

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from scipy.stats import spearmanr

from src.data import DatasetBundle, load_mhealth, load_pamap2, load_uci_har
from src.features import FEATURE_STAT_NAMES, extract_window_features
from src.models import HybridCNNCfC

FIGURES_DIR = RESULTS_DIR / "figures"
SHAP_CHANNEL_CSV = RESULTS_DIR / "shap_sensor_importance.csv"
SHAP_SUMMARY_CSV = RESULTS_DIR / "shap_summary_groups.csv"


def _channel_taxonomy(dataset_key: str, ch_name: str) -> Tuple[str, str]:
    """Map physical channel name to (anatomical_region, sensor_modality)."""
    if dataset_key == "uci_har":
        if ch_name.startswith("body_acc"):
            return "Waist (Smartphone)", "Body Acc"
        if ch_name.startswith("body_gyro"):
            return "Waist (Smartphone)", "Body Gyro"
        return "Waist (Smartphone)", "Total Acc"

    if dataset_key == "mhealth":
        if ch_name.startswith("chest_acc"):
            return "Chest Acc", "Accelerometer"
        if ch_name.startswith("ecg_"):
            return "Chest ECG", "ECG"
        region = "Left Ankle IMU" if ch_name.startswith("left_ankle") else "Right Lower Arm IMU"
        if "_acc_" in ch_name:
            return region, "Accelerometer"
        if "_gyro_" in ch_name:
            return region, "Gyroscope"
        return region, "Magnetometer"

    if dataset_key == "pamap2":
        if ch_name == "heart_rate":
            return "Heart Rate", "Heart Rate"
        if ch_name.startswith("hand_"):
            region = "Hand IMU"
        elif ch_name.startswith("chest_"):
            region = "Chest IMU"
        else:
            region = "Ankle IMU"
        if "acc16g" in ch_name:
            return region, "Accelerometer (16g)"
        if "_gyro_" in ch_name:
            return region, "Gyroscope"
        return region, "Magnetometer"

    raise ValueError(f"Unknown dataset_key '{dataset_key}'")


def _channel_tag(dataset_key: str, n_ch: int, include_hr: bool) -> str:
    if dataset_key == "pamap2":
        return "28ch +HR" if include_hr else "27ch IMU"
    return f"{n_ch}ch"


def _stratified_indices(y: np.ndarray, per_class: int, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen: List[np.ndarray] = []
    for cls_id in np.unique(y):
        cls_idx = np.where(y == cls_id)[0]
        k_take = min(per_class, len(cls_idx))
        picked = rng.choice(cls_idx, size=k_take, replace=False)
        chosen.append(np.sort(picked))
    return np.concatenate(chosen, axis=0)


def _load_bundle(dataset_key: str, scaler_type: str, include_hr: bool) -> DatasetBundle:
    if dataset_key == "uci_har":
        return load_uci_har(scaler_type=scaler_type, include_tabular=False)
    if dataset_key == "mhealth":
        return load_mhealth(scaler_type=scaler_type)
    if dataset_key == "pamap2":
        return load_pamap2(scaler_type=scaler_type, include_heart_rate=include_hr)
    raise ValueError(f"Unsupported dataset_key '{dataset_key}'")


def _normalize_shap_array(sv: Any) -> np.ndarray:
    if isinstance(sv, list):
        return np.stack([np.asarray(a, dtype=np.float64) for a in sv], axis=-1)
    return np.asarray(sv, dtype=np.float64)


def _run_dl_shap(
    dataset_key: str,
    ckpt_path: Path,
    bundle_dl: DatasetBundle,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    dl_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HybridCNNCfC(**dl_ckpt["model_kwargs"])
    model.load_state_dict(dl_ckpt["state_dict"])
    model.eval()

    per_cls_bg = max(4, 50 // bundle_dl.num_classes)
    per_cls_dl = 16 if dataset_key == "uci_har" else 8
    bg_idx = _stratified_indices(bundle_dl.train.y, per_class=per_cls_bg, seed=RANDOM_SEED)[:50]
    eval_idx_dl = _stratified_indices(bundle_dl.test.y, per_class=per_cls_dl, seed=RANDOM_SEED)

    bg_tensor = torch.from_numpy(np.ascontiguousarray(bundle_dl.train.X[bg_idx], dtype=np.float32))
    eval_tensor = torch.from_numpy(np.ascontiguousarray(bundle_dl.test.X[eval_idx_dl], dtype=np.float32))

    torch.set_num_threads(4)
    grad_explainer = shap.GradientExplainer(model, bg_tensor)
    sv_grad = _normalize_shap_array(grad_explainer.shap_values(eval_tensor, nsamples=50))
    ch_shap_grad = np.abs(sv_grad).sum(axis=1).mean(axis=(0, 2))
    grad_pct = 100.0 * ch_shap_grad / max(ch_shap_grad.sum(), 1e-12)

    # Channel-masked KernelExplainer cross-check
    per_cls_kern = 4 if dataset_key == "uci_har" else 2
    eval_idx_kern = _stratified_indices(bundle_dl.test.y, per_class=per_cls_kern, seed=RANDOM_SEED)
    n_ch_dl = len(bundle_dl.channel_names)
    ch_shap_kern_samples = []

    with torch.inference_mode():
        for w_idx in eval_idx_kern:
            x_base = bundle_dl.test.X[w_idx]

            def predict_masked(masks: np.ndarray) -> np.ndarray:
                m_arr = np.asarray(masks, dtype=np.float32)
                masked = x_base[None, :, :] * m_arr[:, None, :]
                logits = model(torch.from_numpy(np.ascontiguousarray(masked, dtype=np.float32)))
                return torch.softmax(logits, dim=1).cpu().numpy()

            ke = shap.KernelExplainer(predict_masked, np.zeros((1, n_ch_dl), dtype=np.float32))
            sv_k = _normalize_shap_array(
                ke.shap_values(np.ones((1, n_ch_dl), dtype=np.float32), nsamples=64, silent=True)
            )
            ch_shap_kern_samples.append(np.abs(sv_k[0]).mean(axis=1))

    ch_shap_kern = np.mean(ch_shap_kern_samples, axis=0)
    kernel_pct = 100.0 * ch_shap_kern / max(ch_shap_kern.sum(), 1e-12)
    rho_gk, p_gk = spearmanr(grad_pct, kernel_pct)
    return ch_shap_grad, grad_pct, ch_shap_kern, kernel_pct, float(rho_gk), float(p_gk)


def _append_channel_rows(
    rows: List[Dict[str, Any]],
    dataset_name: str,
    dataset_key: str,
    family: str,
    mname: str,
    expl: str,
    ch_list: List[str],
    ch_tag: str,
    raw_vals: np.ndarray,
    pct_vals: np.ndarray,
) -> None:
    ranks = np.argsort(-pct_vals).argsort() + 1
    for c_idx, ch in enumerate(ch_list):
        region, modality = _channel_taxonomy(dataset_key, ch)
        rows.append(
            {
                "dataset": dataset_name,
                "dataset_key": dataset_key,
                "model_family": family,
                "model_name": mname,
                "channel_tag": ch_tag,
                "explainer": expl,
                "channel_name": ch,
                "anatomical_region": region,
                "sensor_modality": modality,
                "mean_abs_shap": round(float(raw_vals[c_idx]), 6),
                "importance_pct": round(float(pct_vals[c_idx]), 4),
                "rank": int(ranks[c_idx]),
            }
        )


def _run_dataset_shap(dataset_key: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("\n" + "=" * 88)
    print(f"REAL SHAP XAI ANALYSIS: {dataset_key}")
    print("=" * 88)

    cls_obj = joblib.load(MODELS_DIR / dataset_key / "best_classical_extracted.joblib")
    dl_ckpt_path = MODELS_DIR / dataset_key / "best_hybrid_cnn_cfc.pt"
    dl_ckpt = torch.load(dl_ckpt_path, map_location="cpu", weights_only=False)

    cls_scaler = cls_obj["scaler_type"]
    cls_hr = bool(cls_obj.get("include_hr", False))
    dl_scaler = dl_ckpt["scaler_type"]
    dl_hr = bool(dl_ckpt.get("include_hr", False))

    bundle_cls = _load_bundle(dataset_key, scaler_type=cls_scaler, include_hr=cls_hr)
    bundle_dl = (
        bundle_cls
        if (dl_scaler == cls_scaler and dl_hr == cls_hr)
        else _load_bundle(dataset_key, scaler_type=dl_scaler, include_hr=dl_hr)
    )

    # 1. TreeSHAP on best classical extracted model
    per_cls_tree = 20 if dataset_key == "uci_har" else 10
    eval_idx_tree = _stratified_indices(bundle_cls.test.y, per_class=per_cls_tree, seed=RANDOM_SEED)
    F_eval = cls_obj["feat_scaler"].transform(extract_window_features(bundle_cls.test.X[eval_idx_tree]))

    tree_explainer = shap.TreeExplainer(cls_obj["model"])
    sv_tree = _normalize_shap_array(tree_explainer.shap_values(F_eval))
    feat_abs_shap = np.abs(sv_tree).mean(axis=(0, 2))

    ch_names_cls = bundle_cls.channel_names
    n_ch_cls = len(ch_names_cls)
    n_stats = len(FEATURE_STAT_NAMES)
    saved_feat_names = cls_obj["feature_names"]
    assert len(saved_feat_names) == n_stats * n_ch_cls

    ch_shap_tree = np.zeros(n_ch_cls, dtype=np.float64)
    for s_idx, stat_name in enumerate(FEATURE_STAT_NAMES):
        for c_idx in range(n_ch_cls):
            f_idx = s_idx * n_ch_cls + c_idx
            assert saved_feat_names[f_idx] == f"{ch_names_cls[c_idx]}_{stat_name}"
            ch_shap_tree[c_idx] += feat_abs_shap[f_idx]

    tree_pct = 100.0 * ch_shap_tree / max(ch_shap_tree.sum(), 1e-12)
    cls_tag = _channel_tag(dataset_key, n_ch_cls, cls_hr)
    top_feat_order = np.argsort(feat_abs_shap)[::-1][:5]
    print(f"  [TreeSHAP] {cls_obj['model_name']} ({cls_tag}, {cls_scaler}, N={len(eval_idx_tree)}):")
    print("    Top-5 extracted features:", [(saved_feat_names[i], round(float(feat_abs_shap[i]), 5)) for i in top_feat_order])

    # 2. GradientSHAP + KernelSHAP cross-check on primary HybridCNNCfC
    ch_shap_grad, grad_pct, ch_shap_kern, kernel_pct, rho_gk, p_gk = _run_dl_shap(
        dataset_key, dl_ckpt_path, bundle_dl
    )
    dl_tag = _channel_tag(dataset_key, len(bundle_dl.channel_names), dl_hr)
    print(f"  [GradientSHAP] HybridCNNCfC ({dl_tag}, {dl_scaler}) computed OK")

    if ch_names_cls == bundle_dl.channel_names:
        rho_tg, p_tg = spearmanr(tree_pct, grad_pct)
    else:
        common = [c for c in bundle_dl.channel_names if c in ch_names_cls]
        t_map = {c: tree_pct[i] for i, c in enumerate(ch_names_cls)}
        g_map = {c: grad_pct[i] for i, c in enumerate(bundle_dl.channel_names)}
        rho_tg, p_tg = spearmanr([t_map[c] for c in common], [g_map[c] for c in common])

    print(
        f"  [Consistency {dl_tag}] GradientSHAP vs KernelSHAP rho={rho_gk:.3f} (p={p_gk:.2e}) | "
        f"TreeSHAP vs GradientSHAP rho={rho_tg:.3f} (p={p_tg:.2e})"
    )

    rows: List[Dict[str, Any]] = []
    _append_channel_rows(rows, bundle_cls.name, dataset_key, "Classical_ML", cls_obj["model_name"], "TreeExplainer", ch_names_cls, cls_tag, ch_shap_tree, tree_pct)
    _append_channel_rows(rows, bundle_dl.name, dataset_key, "Deep_Learning", "HybridCNNCfC", "GradientExplainer", bundle_dl.channel_names, dl_tag, ch_shap_grad, grad_pct)
    _append_channel_rows(rows, bundle_dl.name, dataset_key, "Deep_Learning_Check", "HybridCNNCfC", "KernelExplainer_ChannelMask", bundle_dl.channel_names, dl_tag, ch_shap_kern, kernel_pct)

    cons_list: List[Dict[str, Any]] = [
        {
            "dataset_key": dataset_key,
            "dataset": bundle_dl.name,
            "classical_model": f"{cls_obj['model_name']} ({cls_tag}, {cls_scaler})",
            "dl_model": f"HybridCNNCfC ({dl_tag}, {dl_scaler})",
            "spearman_grad_vs_kernel": round(float(rho_gk), 4),
            "p_grad_vs_kernel": float(p_gk),
            "spearman_tree_vs_grad": round(float(rho_tg), 4),
            "p_tree_vs_grad": float(p_tg),
        }
    ]

    # 3. Apples-to-apples 28ch (+HR) HybridCNNCfC SHAP on PAMAP2 if saved checkpoint exists
    hr_ckpt_path = MODELS_DIR / "pamap2" / "best_hybrid_cnn_cfc_hr.pt"
    if dataset_key == "pamap2" and hr_ckpt_path.exists():
        hr_ckpt = torch.load(hr_ckpt_path, map_location="cpu", weights_only=False)
        bundle_hr = bundle_cls if cls_hr else _load_bundle("pamap2", scaler_type=hr_ckpt["scaler_type"], include_hr=True)
        g_hr, g_hr_pct, k_hr, k_hr_pct, rho_gk_hr, p_gk_hr = _run_dl_shap("pamap2", hr_ckpt_path, bundle_hr)
        hr_tag = "28ch +HR"
        rho_tg_hr, p_tg_hr = spearmanr(tree_pct, g_hr_pct) if ch_names_cls == bundle_hr.channel_names else (np.nan, np.nan)
        print(f"  [GradientSHAP {hr_tag}] HybridCNNCfC ({hr_tag}, {hr_ckpt['scaler_type']}) | HR share={g_hr_pct[0]:.2f}%")
        print(
            f"  [Consistency {hr_tag}] GradientSHAP vs KernelSHAP rho={rho_gk_hr:.3f} (p={p_gk_hr:.2e}) | "
            f"TreeSHAP vs GradientSHAP rho={rho_tg_hr:.3f} (p={p_tg_hr:.2e})"
        )
        _append_channel_rows(rows, bundle_hr.name, "pamap2", "Deep_Learning_HR", "HybridCNNCfC", "GradientExplainer", bundle_hr.channel_names, hr_tag, g_hr, g_hr_pct)
        _append_channel_rows(rows, bundle_hr.name, "pamap2", "Deep_Learning_HR_Check", "HybridCNNCfC", "KernelExplainer_ChannelMask", bundle_hr.channel_names, hr_tag, k_hr, k_hr_pct)
        cons_list.append(
            {
                "dataset_key": "pamap2",
                "dataset": bundle_hr.name,
                "classical_model": f"{cls_obj['model_name']} ({cls_tag}, {cls_scaler})",
                "dl_model": f"HybridCNNCfC ({hr_tag}, {hr_ckpt['scaler_type']})",
                "spearman_grad_vs_kernel": round(float(rho_gk_hr), 4),
                "p_grad_vs_kernel": float(p_gk_hr),
                "spearman_tree_vs_grad": round(float(rho_tg_hr), 4),
                "p_tree_vs_grad": float(p_tg_hr),
            }
        )
        if bundle_hr is not bundle_cls:
            del bundle_hr

    del bundle_cls, bundle_dl
    gc.collect()
    return rows, cons_list


def _plot_shap_figures(df_ch: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    main_df = df_ch[df_ch["model_family"].isin(["Classical_ML", "Deep_Learning", "Deep_Learning_HR"])].copy()
    main_df["Model"] = main_df["model_name"] + " (" + main_df["explainer"].str.replace("Explainer", "SHAP") + ", " + main_df["channel_tag"] + ")"

    datasets = ["uci_har", "mhealth", "pamap2"]
    titles = {"uci_har": "UCI HAR (Waist)", "mhealth": "mHealth (3 Body Sites)", "pamap2": "PAMAP2 Protocol (3 IMUs ± HR)"}

    # 1. Anatomical Region & Sensor Modality importance (2 x 3)
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.5))
    for col_idx, ds in enumerate(datasets):
        ds_sub = main_df[main_df["dataset_key"] == ds]

        reg_df = (
            ds_sub.groupby(["anatomical_region", "Model"], as_index=False)["importance_pct"]
            .sum()
            .sort_values("importance_pct", ascending=False)
        )
        ax_top = axes[0, col_idx]
        sns.barplot(data=reg_df, x="anatomical_region", y="importance_pct", hue="Model", ax=ax_top, palette="Set2")
        ax_top.set_title(f"{titles[ds]} — Anatomical Region (%)", fontweight="bold", pad=10)
        ax_top.set_xlabel("")
        ax_top.set_ylabel("Total |SHAP| Share (%)" if col_idx == 0 else "")
        ax_top.tick_params(axis="x", rotation=20)
        ax_top.grid(axis="y", linestyle="--", alpha=0.5)
        ax_top.legend(fontsize=7.8, loc="upper right")

        mod_df = (
            ds_sub.groupby(["sensor_modality", "Model"], as_index=False)["importance_pct"]
            .sum()
            .sort_values("importance_pct", ascending=False)
        )
        ax_bot = axes[1, col_idx]
        sns.barplot(data=mod_df, x="sensor_modality", y="importance_pct", hue="Model", ax=ax_bot, palette="viridis")
        ax_bot.set_title(f"{titles[ds]} — Sensor Modality (%)", fontweight="bold", pad=10)
        ax_bot.set_xlabel("Sensor Modality")
        ax_bot.set_ylabel("Total |SHAP| Share (%)" if col_idx == 0 else "")
        ax_bot.tick_params(axis="x", rotation=20)
        ax_bot.grid(axis="y", linestyle="--", alpha=0.5)
        ax_bot.legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Real SHAP Explainability (TreeExplainer & GradientExplainer) on Held-Out Test Subjects",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    out1 = FIGURES_DIR / "shap_anatomical_importance.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out1}")

    # 2. Top-12 Channels per dataset (1 x 3)
    fig, axes = plt.subplots(1, 3, figsize=(20.5, 7.6))
    for col_idx, ds in enumerate(datasets):
        ds_sub = main_df[main_df["dataset_key"] == ds]
        avg_order = (
            ds_sub.groupby("channel_name", as_index=False)["importance_pct"]
            .mean()
            .sort_values("importance_pct", ascending=False)
            .head(12)["channel_name"]
            .tolist()
        )
        top_df = ds_sub[ds_sub["channel_name"].isin(avg_order)].copy()
        ax = axes[col_idx]
        sns.barplot(
            data=top_df,
            y="channel_name",
            x="importance_pct",
            hue="Model",
            order=avg_order,
            ax=ax,
            palette="Paired",
        )
        ax.set_title(f"{titles[ds]} — Top Channels (%)", fontweight="bold", pad=10)
        ax.set_xlabel("Channel |SHAP| Share (%)")
        ax.set_ylabel("Physical Sensor Channel" if col_idx == 0 else "")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.legend(fontsize=7.8, loc="lower right")

    fig.suptitle("Top Physical Sensor Channels by Real |SHAP| Attribution", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out2 = FIGURES_DIR / "shap_top_channels.png"
    fig.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out2}")


def main() -> None:
    configure_runtime()
    all_rows: List[Dict[str, Any]] = []
    consistency_rows: List[Dict[str, Any]] = []

    for ds_key in ["uci_har", "mhealth", "pamap2"]:
        rows, cons_list = _run_dataset_shap(ds_key)
        all_rows.extend(rows)
        consistency_rows.extend(cons_list)

    df_ch = pd.DataFrame(all_rows)
    df_ch.to_csv(SHAP_CHANNEL_CSV, index=False)

    main_df = df_ch[df_ch["model_family"].isin(["Classical_ML", "Deep_Learning", "Deep_Learning_HR"])].copy()
    group_rows: List[Dict[str, Any]] = []
    for (ds_key, ds_name, mf, mname, ctag, expl), grp in main_df.groupby(
        ["dataset_key", "dataset", "model_family", "model_name", "channel_tag", "explainer"], sort=False
    ):
        for gtype, col in [("anatomical_region", "anatomical_region"), ("sensor_modality", "sensor_modality")]:
            agg = grp.groupby(col, as_index=False)["importance_pct"].sum().sort_values("importance_pct", ascending=False)
            for r in agg.itertuples(index=False):
                group_rows.append(
                    {
                        "dataset_key": ds_key,
                        "dataset": ds_name,
                        "model_family": mf,
                        "model_name": mname,
                        "channel_tag": ctag,
                        "explainer": expl,
                        "group_type": gtype,
                        "group_name": getattr(r, col),
                        "importance_pct": round(float(r.importance_pct), 4),
                    }
                )
    for c in consistency_rows:
        group_rows.append(
            {
                "dataset_key": c["dataset_key"],
                "dataset": c["dataset"],
                "model_family": "Cross_Check",
                "model_name": f"{c['classical_model']} vs {c['dl_model']}",
                "channel_tag": c["dl_model"],
                "explainer": "Spearman_Grad_vs_Kernel",
                "group_type": "consistency",
                "group_name": "grad_vs_kernel_rho",
                "importance_pct": c["spearman_grad_vs_kernel"],
            }
        )
        group_rows.append(
            {
                "dataset_key": c["dataset_key"],
                "dataset": c["dataset"],
                "model_family": "Cross_Check",
                "model_name": f"{c['classical_model']} vs {c['dl_model']}",
                "channel_tag": c["dl_model"],
                "explainer": "Spearman_Tree_vs_Grad",
                "group_type": "consistency",
                "group_name": "tree_vs_grad_rho",
                "importance_pct": c["spearman_tree_vs_grad"],
            }
        )

    df_grp = pd.DataFrame(group_rows)
    df_grp.to_csv(SHAP_SUMMARY_CSV, index=False)
    print(f"\nSaved {SHAP_CHANNEL_CSV} ({len(df_ch)} rows) and {SHAP_SUMMARY_CSV} ({len(df_grp)} rows)")

    _plot_shap_figures(df_ch)
    plt.close("all")


if __name__ == "__main__":
    main()
