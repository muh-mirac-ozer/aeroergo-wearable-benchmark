"""Stage 4: Split-Conformal Prediction (APS/RAPS), Conformal Risk Control (CRC), and OOD/Fault Detection."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / float(temp)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def nll_np(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def brier_np(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    onehot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece_mce_np(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            gap = abs(float(accs[mask].mean()) - float(confs[mask].mean()))
            ece += (cnt / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def fit_temperature_val_only(z_val: np.ndarray, y_val: np.ndarray) -> float:
    res = minimize_scalar(
        lambda t: nll_np(softmax_np(z_val, temp=t), y_val),
        bounds=(0.10, 3.0),
        method="bounded",
    )
    return float(res.x)


def _aps_raps_scores(
    probs: np.ndarray,
    y_true: np.ndarray,
    u_rand: np.ndarray,
    lam_reg: float = 0.0,
    k_reg: int = 1,
) -> np.ndarray:
    """Compute APS (lam_reg=0) or RAPS (lam_reg>0) nonconformity scores for each sample."""
    n = len(y_true)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p = probs[i]
        order = np.argsort(-p, kind="stable")
        rank = int(np.where(order == y_true[i])[0][0])  # 0-based rank
        cum_before = float(np.sum(p[order[:rank]]))
        reg = lam_reg * max(0, (rank + 1) - k_reg)
        scores[i] = cum_before + float(u_rand[i]) * float(p[order[rank]]) + reg
    return scores


def _aps_raps_sets(
    probs: np.ndarray,
    q_hat: float,
    u_rand: np.ndarray,
    lam_reg: float = 0.0,
    k_reg: int = 1,
) -> List[np.ndarray]:
    """Construct exact randomized APS/RAPS prediction sets {c : E(x, c) <= q_hat} (non-empty fallback)."""
    n, _ = probs.shape
    sets: List[np.ndarray] = []
    for i in range(n):
        p = probs[i]
        order = np.argsort(-p, kind="stable")
        cum_before = 0.0
        picked = []
        for rank, cls_id in enumerate(order):
            reg = lam_reg * max(0, (rank + 1) - k_reg)
            if cum_before + reg > q_hat:
                break
            score_r = cum_before + float(u_rand[i]) * float(p[cls_id]) + reg
            if score_r <= q_hat:
                picked.append(int(cls_id))
            cum_before += float(p[cls_id])
        if not picked:
            picked = [int(order[0])]
        sets.append(np.asarray(picked, dtype=np.int64))
    return sets


def _tune_raps_val_only(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    u_cal: np.ndarray,
    alpha: float,
) -> Tuple[float, int]:
    """Tune RAPS (lam_reg, k_reg) strictly inside S_va split to minimize set size while meeting coverage."""
    n = len(y_cal)
    if n < 40:
        return 0.05, 1
    half = n // 2
    p_sub_cal, y_sub_cal, u_sub_cal = p_cal[:half], y_cal[:half], u_cal[:half]
    p_sub_eval, y_sub_eval, u_sub_eval = p_cal[half:], y_cal[half:], u_cal[half:]
    q_level = min(1.0, np.ceil((half + 1) * (1.0 - alpha)) / float(half))

    best_lam, best_k = 0.05, 1
    best_sz = 1e9
    for k_cand in (1, 2, 3):
        for lam_cand in (0.01, 0.05, 0.1, 0.2, 0.5):
            sc = _aps_raps_scores(p_sub_cal, y_sub_cal, u_sub_cal, lam_reg=lam_cand, k_reg=k_cand)
            qh = float(np.quantile(sc, q_level, method="higher"))
            sets = _aps_raps_sets(p_sub_eval, qh, u_sub_eval, lam_reg=lam_cand, k_reg=k_cand)
            cov = float(np.mean([int(y_sub_eval[i] in sets[i]) for i in range(len(y_sub_eval))]))
            sz = float(np.mean([len(s) for s in sets]))
            if cov >= (1.0 - alpha - 0.015) and sz < best_sz:
                best_sz = sz
                best_lam, best_k = lam_cand, k_cand
    return float(best_lam), int(best_k)


def evaluate_split_conformal(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    alphas: Sequence[float] = (0.05, 0.10, 0.15),
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Evaluate finite-sample Split Conformal Prediction (APS & val-tuned RAPS) on held-out S_va."""
    rng = np.random.default_rng(seed)
    u_cal = rng.uniform(0.0, 1.0, size=len(y_cal))
    u_test = rng.uniform(0.0, 1.0, size=len(y_test))
    n_cal = len(y_cal)
    rows: List[Dict[str, Any]] = []

    for method in ("APS", "RAPS"):
        for alpha in alphas:
            if method == "APS":
                lam_reg, k_reg = 0.0, 1
            else:
                lam_reg, k_reg = _tune_raps_val_only(p_cal, y_cal, u_cal, float(alpha))
            cal_scores = _aps_raps_scores(p_cal, y_cal, u_cal, lam_reg=lam_reg, k_reg=k_reg)
            q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / float(n_cal))
            q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
            pred_sets = _aps_raps_sets(p_test, q_hat, u_test, lam_reg=lam_reg, k_reg=k_reg)
            cov = float(np.mean([int(y_test[i] in pred_sets[i]) for i in range(len(y_test))]))
            avg_sz = float(np.mean([len(s) for s in pred_sets]))
            singleton_rate = float(np.mean([len(s) == 1 for s in pred_sets]))
            rows.append(
                {
                    "method": method,
                    "alpha": float(alpha),
                    "target_coverage": round(1.0 - float(alpha), 4),
                    "n_cal": int(n_cal),
                    "q_hat": round(q_hat, 6),
                    "empirical_coverage": round(cov, 6),
                    "avg_set_size": round(avg_sz, 4),
                    "singleton_rate": round(singleton_rate, 6),
                }
            )
    return rows


def _cumulative_sets_for_lambda(probs: np.ndarray, lam: float) -> List[np.ndarray]:
    """Monotone nested set family C_lambda(x): cumulative softmax probability up to lambda (>=1 class)."""
    n, k = probs.shape
    out: List[np.ndarray] = []
    for i in range(n):
        p = probs[i]
        order = np.argsort(-p, kind="stable")
        picked = [int(order[0])]
        cum = float(p[order[0]])
        for j in range(1, k):
            if cum >= lam - 1e-9:
                break
            picked.append(int(order[j]))
            cum += float(p[order[j]])
        out.append(np.asarray(picked, dtype=np.int64))
    return out


def evaluate_conformal_risk_control(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    risk_map: Dict[int, Tuple[int, int]],
    alpha_risks: Sequence[float] = (0.01, 0.02, 0.05),
) -> List[Dict[str, Any]]:
    """Conformal Risk Control (Angelopoulos et al., ICLR 2024) for bounded High-Risk REBA FNR.

    Monotone risk loss:
      L(C_lambda(x), y) = 1{g(y) == 2 and max_{c in C_lambda(x)} g(c) < 2}.
    Also compares against Raw Argmax, Calibrated Argmax, and 20% Selective Deferral.
    """
    tiers_cal = np.array([risk_map[int(c)][0] for c in y_cal], dtype=np.int64)
    tiers_test = np.array([risk_map[int(c)][0] for c in y_test], dtype=np.int64)
    hi_cal_idx = np.where(tiers_cal == 2)[0]
    hi_test_idx = np.where(tiers_test == 2)[0]
    n_hr_cal = len(hi_cal_idx)

    rows: List[Dict[str, Any]] = []

    # 1. Calibrated Argmax baseline
    pred_arg = np.argmax(p_test, axis=1)
    pred_tier_arg = np.array([risk_map[int(c)][0] for c in pred_arg], dtype=np.int64)
    non_hi_test_idx = np.where(tiers_test < 2)[0]
    fnr_arg = float(np.mean(pred_tier_arg[hi_test_idx] < 2)) if len(hi_test_idx) else 0.0
    fpr_arg = float(np.mean(pred_tier_arg[non_hi_test_idx] == 2)) if len(non_hi_test_idx) else 0.0
    alert_arg = float(np.mean(pred_tier_arg == 2))
    rows.append(
        {
            "strategy": "Calibrated Argmax",
            "alpha_risk": 1.0,
            "n_hr_cal": int(n_hr_cal),
            "lambda_hat": 0.0,
            "high_risk_fnr": round(fnr_arg, 6),
            "high_risk_recall": round(1.0 - fnr_arg, 6),
            "high_risk_fpr": round(fpr_arg, 6),
            "high_risk_alarm_rate": round(alert_arg, 6),
            "avg_set_size": 1.0,
            "ambiguity_rate": 0.0,
            "finite_sample_feasible": True,
        }
    )

    # 2. Fixed 20% selective deferral baseline (on calibrated confidence)
    confs = np.max(p_test, axis=1)
    order = np.argsort(-confs)
    keep = order[: max(1, int(round(0.80 * len(y_test))))]
    hi_keep = keep[tiers_test[keep] == 2]
    non_hi_keep = keep[tiers_test[keep] < 2]
    fnr_def20 = float(np.mean(pred_tier_arg[hi_keep] < 2)) if len(hi_keep) else 0.0
    fpr_def20 = float(np.mean(pred_tier_arg[non_hi_keep] == 2)) if len(non_hi_keep) else 0.0
    rows.append(
        {
            "strategy": "Selective Deferral (20%)",
            "alpha_risk": 0.20,
            "n_hr_cal": int(n_hr_cal),
            "lambda_hat": round(float(confs[keep[-1]]), 4),
            "high_risk_fnr": round(fnr_def20, 6),
            "high_risk_recall": round(1.0 - fnr_def20, 6),
            "high_risk_fpr": round(fpr_def20, 6),
            "high_risk_alarm_rate": round(float(np.mean(pred_tier_arg[keep] == 2)), 6),
            "avg_set_size": 1.0,
            "ambiguity_rate": 0.20,
            "finite_sample_feasible": False,
        }
    )

    # 3A. Two-Tier Binary/Ordinal High-Risk Trigger CRC over p_high(x) = sum_{c: r(c)>=8} p_c(x)
    # Calibrate descending threshold tau_CRC in [0, 1] such that L(tau, x, y) = 1{g(y)=2 and p_high(x) < tau} satisfies CRC bound.
    hr_classes = np.array([c for c, (tier, score) in risk_map.items() if tier == 2 or score >= 8], dtype=np.int64)
    p_high_cal = np.sum(p_cal[:, hr_classes], axis=1) if len(hr_classes) else np.zeros(len(p_cal))
    p_high_test = np.sum(p_test[:, hr_classes], axis=1) if len(hr_classes) else np.zeros(len(p_test))
    tau_grid = np.linspace(0.50, 0.00, 101)  # descending: smaller tau triggers more conservatively high-risk

    for alpha_r in alpha_risks:
        feasible = (1.0 / (n_hr_cal + 1.0)) <= float(alpha_r) if n_hr_cal > 0 else False
        tau_hat = 0.0
        for tau in tau_grid:
            if n_hr_cal == 0:
                tau_hat = 0.0
                break
            rc_hat = float(np.mean(p_high_cal[hi_cal_idx] < float(tau)))
            crc_bound = (n_hr_cal / float(n_hr_cal + 1.0)) * rc_hat + (1.0 / float(n_hr_cal + 1.0))
            if crc_bound <= float(alpha_r):
                tau_hat = float(tau)
                break

        trig_test = (p_high_test >= tau_hat) | (pred_tier_arg == 2)
        fnr_trig = float(np.mean(~trig_test[hi_test_idx])) if len(hi_test_idx) else 0.0
        fpr_trig = float(np.mean(trig_test[non_hi_test_idx])) if len(non_hi_test_idx) else 0.0
        # Trigger-augmented effective set size: 1 if top-1 already matches or non-triggered, 2 when escalated while top-1 < Tier 2
        escalated = trig_test & (pred_tier_arg < 2)
        avg_sz_trig = 1.0 + float(np.mean(escalated))
        rows.append(
            {
                "strategy": f"CRC-Trigger (alpha={alpha_r:.2f})",
                "alpha_risk": float(alpha_r),
                "n_hr_cal": int(n_hr_cal),
                "lambda_hat": round(tau_hat, 4),
                "high_risk_fnr": round(fnr_trig, 6),
                "high_risk_recall": round(1.0 - fnr_trig, 6),
                "high_risk_fpr": round(fpr_trig, 6),
                "high_risk_alarm_rate": round(float(np.mean(trig_test)), 6),
                "avg_set_size": round(avg_sz_trig, 4),
                "ambiguity_rate": round(float(np.mean(escalated)), 6),
                "finite_sample_feasible": bool(feasible),
            }
        )

    # 3B. Multi-class Conformal Risk Control (CRC-Set, Angelopoulos et al. ICLR 2024 Theorem 1)
    lam_grid = np.linspace(0.50, 1.00, 101)
    p_hr_cal = p_cal[hi_cal_idx] if n_hr_cal > 0 else np.zeros((0, p_cal.shape[1]))
    for alpha_r in alpha_risks:
        feasible = (1.0 / (n_hr_cal + 1.0)) <= float(alpha_r) if n_hr_cal > 0 else False
        lam_hat = 1.0
        for lam in lam_grid:
            if n_hr_cal == 0:
                lam_hat = 1.0
                break
            sets_hr = _cumulative_sets_for_lambda(p_hr_cal, float(lam))
            losses = [1.0 if max(risk_map[int(c)][0] for c in s) < 2 else 0.0 for s in sets_hr]
            rc_hat = float(np.mean(losses))
            crc_bound = (n_hr_cal / float(n_hr_cal + 1.0)) * rc_hat + (1.0 / float(n_hr_cal + 1.0))
            if crc_bound <= float(alpha_r):
                lam_hat = float(lam)
                break

        test_sets = _cumulative_sets_for_lambda(p_test, lam_hat)
        test_max_tier = np.array([max(risk_map[int(c)][0] for c in s) for s in test_sets], dtype=np.int64)
        fnr_crc = float(np.mean(test_max_tier[hi_test_idx] < 2)) if len(hi_test_idx) else 0.0
        fpr_crc = float(np.mean(test_max_tier[non_hi_test_idx] == 2)) if len(non_hi_test_idx) else 0.0
        alarm_crc = float(np.mean(test_max_tier == 2))
        avg_sz = float(np.mean([len(s) for s in test_sets]))
        ambig = float(np.mean([len(s) > 1 for s in test_sets]))

        rows.append(
            {
                "strategy": f"CRC-Set (alpha={alpha_r:.2f})",
                "alpha_risk": float(alpha_r),
                "n_hr_cal": int(n_hr_cal),
                "lambda_hat": round(lam_hat, 4),
                "high_risk_fnr": round(fnr_crc, 6),
                "high_risk_recall": round(1.0 - fnr_crc, 6),
                "high_risk_fpr": round(fpr_crc, 6),
                "high_risk_alarm_rate": round(alarm_crc, 6),
                "avg_set_size": round(avg_sz, 4),
                "ambiguity_rate": round(ambig, 6),
                "finite_sample_feasible": bool(feasible),
            }
        )
    return rows


@torch.inference_mode()
def evaluate_ood_fault_detection(
    model: torch.nn.Module,
    X_clean: np.ndarray,
    perturbed_batches: Dict[str, np.ndarray],
    X_cal: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Measure OOD / sensor-fault detection AUROC & AUPRC using Reliability Gate, Frontend Quality Drift & Entropy."""
    model.eval()

    # Optional healthy physical baseline fit strictly on validation set S_va (zero test leakage)
    q_mean, q_std = None, None
    if X_cal is not None and hasattr(model, "frontend"):
        q_vals = []
        for s in range(0, len(X_cal), 256):
            xb = torch.from_numpy(np.ascontiguousarray(X_cal[s : s + 256], dtype=np.float32))
            _, qf = model.frontend(xb)
            q_vals.append(qf.cpu().numpy())
        q_cat = np.concatenate(q_vals, axis=0)  # (N_val, C_eff, 4)
        q_mean = np.mean(q_cat, axis=0, keepdims=True)
        q_std = np.std(q_cat, axis=0, keepdims=True) + 0.10

    def _scores(X_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        gate_faults, pred_ents, q_drifts = [], [], []
        for s in range(0, len(X_in), 256):
            xb = torch.from_numpy(np.ascontiguousarray(X_in[s : s + 256], dtype=np.float32))
            if hasattr(model, "forward_with_aux"):
                logits, aux = model.forward_with_aux(xb)
                alpha = aux["alpha"]
                gf = (1.0 - torch.amin(alpha, dim=-1)) + 0.5 * (1.0 - torch.mean(alpha, dim=-1))
                gate_faults.append(gf.cpu().numpy())
            else:
                logits = model(xb)
                gate_faults.append(np.zeros(xb.size(0), dtype=np.float32))
            if q_mean is not None and hasattr(model, "frontend"):
                _, qf = model.frontend(xb)
                z_q = np.abs(qf.cpu().numpy() - q_mean) / q_std
                # Max + mean physical quality drift across channels/descriptors
                qd = 0.5 * np.max(z_q, axis=(1, 2)) + 0.5 * np.mean(z_q, axis=(1, 2))
                q_drifts.append(qd.astype(np.float32))
            else:
                q_drifts.append(np.zeros(xb.size(0), dtype=np.float32))
            probs = torch.softmax(logits, dim=-1).clamp(min=1e-8)
            ent = -torch.sum(probs * torch.log(probs), dim=-1)
            pred_ents.append(ent.cpu().numpy())
        return (
            np.concatenate(gate_faults, axis=0),
            np.concatenate(pred_ents, axis=0),
            np.concatenate(q_drifts, axis=0),
        )

    gf_c, ent_c, qd_c = _scores(X_clean)
    rows: List[Dict[str, Any]] = []
    for fault_name, X_f in perturbed_batches.items():
        gf_f, ent_f, qd_f = _scores(X_f)
        y_bin = np.concatenate([np.zeros(len(X_clean), dtype=np.int64), np.ones(len(X_f), dtype=np.int64)])
        s_gate = np.concatenate([gf_c, gf_f])
        s_ent = np.concatenate([ent_c, ent_f])
        s_qd = np.concatenate([qd_c, qd_f])
        # Dual-pathway detector: localized gate suppression + val-calibrated frontend physical quality shift + entropy
        s_comb = (
            (s_qd / (np.std(s_qd) + 1e-6))
            + 0.65 * (np.maximum(s_gate, 0.0) / (np.std(s_gate) + 1e-6))
            + 0.25 * (s_ent / (np.std(s_ent) + 1e-6))
        )

        for detector, score_vec in [
            ("Reliability Gate (1 - alpha)", s_gate),
            ("Predictive Entropy", s_ent),
            ("PhysGuard Combined Score", s_comb),
        ]:
            auroc = float(roc_auc_score(y_bin, score_vec)) if np.std(score_vec) > 1e-9 else 0.5
            auprc = float(average_precision_score(y_bin, score_vec)) if np.std(score_vec) > 1e-9 else 0.5
            rows.append(
                {
                    "fault_scenario": fault_name,
                    "detector": detector,
                    "auroc": round(auroc, 6),
                    "auprc": round(auprc, 6),
                    "clean_mean_score": round(float(np.mean(score_vec[: len(X_clean)])), 6),
                    "fault_mean_score": round(float(np.mean(score_vec[len(X_clean) :])), 6),
                }
            )
    return rows
