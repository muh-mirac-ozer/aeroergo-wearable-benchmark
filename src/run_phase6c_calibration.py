"""Phase 6C: Val-Only Temperature Scaling Calibration (ECE/MCE/Brier) & Safety-Critical Selective Prediction."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score

from src.config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR, configure_runtime

configure_runtime()
import matplotlib.pyplot as plt

from src.data import load_mhealth, load_pamap2, load_uci_har
from src.data.base import ChannelScaler
from src.features import extract_window_features
from src.models import HybridCNNCfC, TinyHAR
from src.xai.ergonomics import RISK_MAP

OUT_CSV = RESULTS_DIR / "phase6c_calibration_selective.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

TORCH_MAP = {"HybridCNNCfC": HybridCNNCfC, "TinyHAR": TinyHAR}


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / float(temp)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def _brier_multiclass(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    onehot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _ece_mce(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_confs = np.full(n_bins, np.nan)
    bin_accs = np.full(n_bins, np.nan)
    bin_counts = np.zeros(n_bins, dtype=int)
    n = len(y_true)

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        bin_counts[i] = cnt
        if cnt > 0:
            b_acc = float(accs[mask].mean())
            b_conf = float(confs[mask].mean())
            bin_accs[i] = b_acc
            bin_confs[i] = b_conf
            gap = abs(b_acc - b_conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce), bin_confs, bin_accs, bin_counts


def _fit_temperature_on_val(Z_val: np.ndarray, y_val: np.ndarray) -> float:
    """Strictly leak-free scalar temperature optimization on val NLL only."""
    res = minimize_scalar(
        lambda t: _nll(_softmax_np(Z_val, temp=t), y_val),
        bounds=(0.05, 10.0),
        method="bounded",
    )
    return float(res.x)


@torch.inference_mode()
def _torch_logits(ckpt_path: Path, X_val_raw: np.ndarray, X_test_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TORCH_MAP[str(ckpt["model_class"])](**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    sc = ChannelScaler(scaler_type=str(ckpt["scaler_type"]))
    sc.center_ = np.asarray(ckpt["scaler_center"], dtype=np.float32)
    sc.scale_ = np.asarray(ckpt["scaler_scale"], dtype=np.float32)

    def _run(X_r: np.ndarray) -> np.ndarray:
        X_sc = sc.transform(X_r)
        outs = []
        for s in range(0, len(X_sc), 256):
            outs.append(model(torch.from_numpy(X_sc[s : s + 256])).cpu().numpy())
        return np.concatenate(outs, axis=0)

    return _run(X_val_raw), _run(X_test_raw)


def _classical_logprobs(joblib_path: Path, X_val_raw: np.ndarray, X_test_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obj = joblib.load(joblib_path)
    clf = obj["model"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    sig_sc = obj["signal_scaler"]
    feat_sc = obj["feat_scaler"]

    def _run(X_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        F = feat_sc.transform(extract_window_features(sig_sc.transform(X_r)))
        if hasattr(clf, "predict_proba"):
            probs = np.asarray(clf.predict_proba(F), dtype=np.float64)
            logp = np.log(np.clip(probs, 1e-6, 1.0))
        else:
            scores = np.asarray(clf.decision_function(F), dtype=np.float64)
            probs = _softmax_np(scores, 1.0)
            logp = scores
        return logp, probs

    z_va, p_va_raw = _run(X_val_raw)
    z_te, p_te_raw = _run(X_test_raw)
    return z_va, z_te, p_va_raw, p_te_raw


def _unscale_bundle(bundle) -> Tuple[np.ndarray, np.ndarray]:
    X_val_raw = np.ascontiguousarray(bundle.val.X * bundle.scaler.scale_ + bundle.scaler.center_, dtype=np.float32)
    X_test_raw = np.ascontiguousarray(bundle.test.X * bundle.scaler.scale_ + bundle.scaler.center_, dtype=np.float32)
    return X_val_raw, X_test_raw


def run_calibration_and_selective() -> Tuple[pd.DataFrame, Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    rows: List[Dict[str, Any]] = []
    rel_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    cfgs = [
        ("uci_har", lambda: load_uci_har(scaler_type="standard", include_tabular=False)),
        ("mhealth", lambda: load_mhealth(scaler_type="robust")),
        ("pamap2", lambda: load_pamap2(scaler_type="standard", include_heart_rate=True)),
    ]

    for ds_key, loader_fn in cfgs:
        b = loader_fn()
        X_val_raw, X_test_raw = _unscale_bundle(b)
        y_val = b.val.y
        y_test = b.test.y
        num_cls = b.num_classes
        labels_all = list(range(num_cls))
        risk_lut = RISK_MAP[ds_key]
        true_tiers = np.array([risk_lut[int(c)][0] for c in y_test], dtype=np.int64)

        print("\n" + "=" * 92)
        print(f"PHASE 6C CALIBRATION & SELECTIVE PREDICTION: {b.name}")
        print("=" * 92)

        d_dir = MODELS_DIR / ds_key
        candidates = [
            ("HybridCNNCfC", "dl", d_dir / ("best_hybrid_cnn_cfc_hr.pt" if ds_key == "pamap2" else "best_hybrid_cnn_cfc.pt")),
            ("TinyHAR", "dl", d_dir / "phase6a_tinyhar.pt"),
            ("Best_Classical_ML", "classical", d_dir / "best_classical_extracted.joblib"),
        ]

        for m_name, m_fam, ckpt_path in candidates:
            if m_fam == "dl":
                z_val, z_test = _torch_logits(ckpt_path, X_val_raw, X_test_raw)
                p_raw = _softmax_np(z_test, 1.0)
            else:
                z_val, z_test, _, p_raw = _classical_logprobs(ckpt_path, X_val_raw, X_test_raw)

            T_opt = _fit_temperature_on_val(z_val, y_val)
            p_cal = _softmax_np(z_test, temp=T_opt)

            ece_raw, mce_raw, bconf_r, bacc_r, _ = _ece_mce(p_raw, y_test, n_bins=15)
            ece_cal, mce_cal, bconf_c, bacc_c, _ = _ece_mce(p_cal, y_test, n_bins=15)
            brier_raw = _brier_multiclass(p_raw, y_test, num_cls)
            brier_cal = _brier_multiclass(p_cal, y_test, num_cls)
            nll_raw = _nll(p_raw, y_test)
            nll_cal = _nll(p_cal, y_test)
            rel_cache[(b.name, m_name)] = (bconf_r, bacc_r, bconf_c, bacc_c)

            print(
                f"  {m_name:18s} | T_val={T_opt:.3f} | ECE: {ece_raw:.4f} -> {ece_cal:.4f} | "
                f"Brier: {brier_raw:.4f} -> {brier_cal:.4f} | NLL: {nll_raw:.4f} -> {nll_cal:.4f}"
            )

            cal_conf = np.max(p_cal, axis=1)
            cal_pred = np.argmax(p_cal, axis=1)
            pred_tiers = np.array([risk_lut[int(c)][0] for c in cal_pred], dtype=np.int64)
            order = np.argsort(-cal_conf)  # highest confidence first

            for defer_rate in [0.0, 0.05, 0.10, 0.15, 0.20]:
                n_keep = max(1, int(round((1.0 - defer_rate) * len(y_test))))
                keep_idx = order[:n_keep]
                cov = n_keep / float(len(y_test))
                conf_cut = float(cal_conf[keep_idx[-1]])
                acc_cov = float(accuracy_score(y_test[keep_idx], cal_pred[keep_idx]))
                f1_cov = float(f1_score(y_test[keep_idx], cal_pred[keep_idx], labels=labels_all, average="macro", zero_division=0))

                hi_mask = true_tiers[keep_idx] == 2
                if hi_mask.any():
                    hi_rec = float(np.mean(pred_tiers[keep_idx][hi_mask] == 2))
                    hi_fnr = 1.0 - hi_rec
                else:
                    hi_rec = 1.0
                    hi_fnr = 0.0

                rows.append(
                    {
                        "dataset_key": ds_key,
                        "dataset": b.name,
                        "model": m_name,
                        "temp_val": round(T_opt, 4),
                        "ece_raw": round(ece_raw, 6),
                        "ece_cal": round(ece_cal, 6),
                        "mce_raw": round(mce_raw, 6),
                        "mce_cal": round(mce_cal, 6),
                        "brier_raw": round(brier_raw, 6),
                        "brier_cal": round(brier_cal, 6),
                        "nll_raw": round(nll_raw, 6),
                        "nll_cal": round(nll_cal, 6),
                        "defer_rate": round(defer_rate, 2),
                        "coverage": round(cov, 4),
                        "conf_threshold_at_cov": round(conf_cut, 4),
                        "selective_accuracy": round(acc_cov, 6),
                        "selective_macro_f1": round(f1_cov, 6),
                        "high_risk_reba_recall": round(hi_rec, 6),
                        "high_risk_reba_fnr": round(hi_fnr, 6),
                    }
                )

        del b, X_val_raw, X_test_raw
        gc.collect()

    df = pd.DataFrame(rows)
    assert int(df.isna().sum().sum()) == 0, "Unexpected NaNs in phase6c_calibration_selective.csv!"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV} ({len(df)} rows, 0 NaNs)")
    return df, rel_cache


def plot_calibration(df: pd.DataFrame, rel_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ds_list = ["UCI_HAR", "mHealth", "PAMAP2_Protocol"]
    palette = {"HybridCNNCfC": "#1D4ED8", "TinyHAR": "#334155", "Best_Classical_ML": "#B91C1C"}

    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.5))

    # Row 0: Reliability Diagram for HybridCNNCfC & Best Classical ML (Raw vs Calibrated)
    for col_idx, ds in enumerate(ds_list):
        ax = axes[0, col_idx]
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
        for m_name, clr in [("HybridCNNCfC", "#1D4ED8"), ("Best_Classical_ML", "#B91C1C")]:
            bconf_r, bacc_r, bconf_c, bacc_c = rel_cache[(ds, m_name)]
            m_r = np.isfinite(bconf_r)
            m_c = np.isfinite(bconf_c)
            ece_r = float(df[(df["dataset"] == ds) & (df["model"] == m_name)].iloc[0]["ece_raw"])
            ece_c = float(df[(df["dataset"] == ds) & (df["model"] == m_name)].iloc[0]["ece_cal"])
            ax.plot(bconf_r[m_r], bacc_r[m_r], linestyle=":", marker="o", ms=4, color=clr, alpha=0.65, label=f"{m_name} Raw (ECE={ece_r:.3f})")
            ax.plot(bconf_c[m_c], bacc_c[m_c], linestyle="-", marker="s", ms=4.5, color=clr, lw=2.0, label=f"{m_name} TempCal (ECE={ece_c:.3f})")
        ax.set_title(f"{ds} — Reliability Diagram (Val-Fit T)", fontweight="bold")
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Test Accuracy")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.5, loc="upper left")

    # Row 1: Selective Prediction High-Risk REBA FNR vs Coverage
    for col_idx, ds in enumerate(ds_list):
        ax = axes[1, col_idx]
        sub = df[df["dataset"] == ds]
        for m_name, clr in palette.items():
            ms = sub[sub["model"] == m_name].sort_values("defer_rate")
            ax.plot(ms["defer_rate"] * 100.0, ms["high_risk_reba_fnr"] * 100.0, marker="o", lw=2.0, color=clr, label=f"{m_name} (High-Risk FNR)")
        ax.set_title(f"{ds} — High-Risk REBA FNR vs Manual Review Deferral", fontweight="bold")
        ax.set_xlabel("Uncertain Windows Deferred to Manual Review (%)")
        ax.set_ylabel("Missed High-Risk REBA FNR (%)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle("Phase 6C: Val-Only Temperature Calibration & Safety-Critical Selective OHS Prediction", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    out_fig = FIGURES_DIR / "phase6c_reliability_and_coverage.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    configure_runtime()
    df, rel_cache = run_calibration_and_selective()
    plot_calibration(df, rel_cache)


if __name__ == "__main__":
    main()
