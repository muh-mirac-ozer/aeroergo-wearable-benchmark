"""Phase 6D: Continuous Unsegmented Stream Decoding (mHealth S9-S10 incl. Null) & 4th External Dataset (UCI HAPT 12-Class)."""

from __future__ import annotations

import gc
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from src.config import (
    DATA_RAW_DIR,
    MHEALTH_CLASS_NAMES,
    MHEALTH_DIR,
    MHEALTH_RAW_CLASS_IDS,
    MHEALTH_SAMPLING_HZ,
    MHEALTH_STEP_SIZE,
    MHEALTH_TEST_SUBJECTS,
    MHEALTH_VAL_SUBJECTS,
    MHEALTH_WINDOW_SIZE,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    UCI_HAR_TEST_SUBJECTS,
    UCI_HAR_TRAIN_SUBJECTS,
    UCI_HAR_VAL_SUBJECTS,
    configure_runtime,
)

configure_runtime()
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.base import (
    ChannelScaler,
    DatasetBundle,
    SplitData,
    slice_pure_windows_from_block,
    validate_disjoint_subjects,
)
from src.features import extract_window_features
from src.models import HybridCNNCfC, TinyHAR, build_classical_model, classical_model_size_kb, count_classical_params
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
from src.data.weights import compute_class_weights, to_sklearn_class_weight
from src.xai.ergonomics import RISK_MAP

UCI_HAPT_DIR = DATA_RAW_DIR / "uci_hapt"
OUT_STREAM_CSV = RESULTS_DIR / "phase6d_continuous_stream.csv"
OUT_EXT_CSV = RESULTS_DIR / "phase6d_external_dataset.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

UCI_HAPT_CHANNELS: List[str] = [
    "raw_acc_x",
    "raw_acc_y",
    "raw_acc_z",
    "raw_gyro_x",
    "raw_gyro_y",
    "raw_gyro_z",
]
UCI_HAPT_CLASS_NAMES: Dict[int, str] = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING",
    6: "STAND_TO_SIT",
    7: "SIT_TO_STAND",
    8: "SIT_TO_LIE",
    9: "LIE_TO_SIT",
    10: "STAND_TO_LIE",
    11: "LIE_TO_STAND",
}


# ---------------------------------------------------------------------------
# Part 1: Continuous Unsegmented mHealth Stream (including Null 0 & Transitions)
# ---------------------------------------------------------------------------
def _scan_continuous_mhealth(subject_ids: List[int]) -> List[Dict[str, Any]]:
    """Return chronological unsegmented sliding windows per subject including null & mixed transitions."""
    label_to_idx = {rid: idx for idx, rid in enumerate(MHEALTH_RAW_CLASS_IDS)}
    streams = []
    for sid in subject_ids:
        df = pd.read_csv(MHEALTH_DIR / f"mHealth_subject{sid}.log", sep=r"\s+", header=None)
        sig = df.iloc[:, :23].to_numpy(dtype=np.float32)
        y_raw = df.iloc[:, 23].to_numpy(dtype=np.int64)
        del df

        wins, kinds, labels = [], [], []
        for s in range(0, len(sig) - MHEALTH_WINDOW_SIZE + 1, MHEALTH_STEP_SIZE):
            e = s + MHEALTH_WINDOW_SIZE
            yw = y_raw[s:e]
            uniq = np.unique(yw)
            wins.append(sig[s:e])
            if len(uniq) == 1 and uniq[0] in label_to_idx:
                kinds.append("pure_active")
                labels.append(label_to_idx[int(uniq[0])])
            elif len(uniq) == 1 and uniq[0] == 0:
                kinds.append("pure_null")
                labels.append(-1)
            else:
                kinds.append("transition_mixed")
                labels.append(-1)
        streams.append(
            {
                "subject": sid,
                "X_raw": np.stack(wins, axis=0).astype(np.float32),
                "kinds": np.array(kinds),
                "y_true": np.array(labels, dtype=np.int64),
            }
        )
    return streams


@torch.inference_mode()
def _infer_probs_dl(ckpt_path: Path, X_raw: np.ndarray) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cls_map = {"HybridCNNCfC": HybridCNNCfC, "TinyHAR": TinyHAR}
    model = cls_map[str(ckpt["model_class"])](**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    sc = ChannelScaler(scaler_type=str(ckpt["scaler_type"]))
    sc.center_ = np.asarray(ckpt["scaler_center"], dtype=np.float32)
    sc.scale_ = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    X_sc = sc.transform(X_raw)
    outs = []
    for s in range(0, len(X_sc), 256):
        z = model(torch.from_numpy(X_sc[s : s + 256]))
        outs.append(torch.softmax(z, dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _infer_probs_classical(joblib_path: Path, X_raw: np.ndarray) -> np.ndarray:
    obj = joblib.load(joblib_path)
    clf = obj["model"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    X_sc = obj["signal_scaler"].transform(X_raw)
    F = obj["feat_scaler"].transform(extract_window_features(X_sc))
    return np.asarray(clf.predict_proba(F), dtype=np.float64)


def _apply_stream_policy(probs: np.ndarray, policy: str, tau: float) -> np.ndarray:
    """Causal stream decoder emitting -1 (NULL/TRANSITION REJECTED) or 0..K-1."""
    raw_pred = np.argmax(probs, axis=1)
    raw_conf = np.max(probs, axis=1)
    if policy == "raw":
        return raw_pred.astype(np.int64)

    gated = np.where(raw_conf >= tau, raw_pred, -1)
    if policy == "conf_gate":
        return gated.astype(np.int64)

    k = 3 if policy == "hysteresis_k3_conf" else 5
    req = (k // 2) + 1
    out = np.full(len(gated), -1, dtype=np.int64)
    for t in range(len(gated)):
        win = gated[max(0, t - k + 1) : t + 1]
        active = win[win >= 0]
        if len(active) < req:
            out[t] = -1
            continue
        counts = Counter(active.tolist())
        top_cls, top_cnt = counts.most_common(1)[0]
        # Tie break by most recent occurrence among classes meeting req
        if top_cnt >= req:
            tied = [c for c, n in counts.items() if n == top_cnt]
            if len(tied) == 1:
                out[t] = int(top_cls)
            else:
                for prev in reversed(active.tolist()):
                    if prev in tied:
                        out[t] = int(prev)
                        break
    return out


def _select_tau_on_val(probs_list: List[np.ndarray], val_streams: List[Dict[str, Any]]) -> float:
    """Select confidence gate tau strictly on Val subjects (S7-S8) optimizing active vs null F1 trade-off."""
    y_all = np.concatenate([s["y_true"] for s in val_streams])
    p_all = np.concatenate(probs_list, axis=0)
    max_c = np.max(p_all, axis=1)
    pred_c = np.argmax(p_all, axis=1)
    is_active = y_all >= 0

    best_tau = 0.70
    best_score = -1.0
    for tau in [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        dec = np.where(max_c >= tau, pred_c, -1)
        active_acc = float(np.mean(dec[is_active] == y_all[is_active]))
        null_rej = float(np.mean(dec[~is_active] == -1))
        # Harmonic balance of preserving true active accuracy while rejecting null/transitions
        score = (2.0 * active_acc * null_rej) / max(active_acc + null_rej, 1e-9)
        if score > best_score:
            best_score = score
            best_tau = tau
    return float(best_tau)


def run_continuous_stream_eval() -> pd.DataFrame:
    print("\n" + "=" * 92)
    print("PHASE 6D PART 1: CONTINUOUS UNSEGMENTED STREAM (mHealth S9-S10 incl. Null & Transitions)")
    print("=" * 92)
    val_streams = _scan_continuous_mhealth(list(MHEALTH_VAL_SUBJECTS))
    test_streams = _scan_continuous_mhealth(list(MHEALTH_TEST_SUBJECTS))

    n_pa = sum(int((s["kinds"] == "pure_active").sum()) for s in test_streams)
    n_pn = sum(int((s["kinds"] == "pure_null").sum()) for s in test_streams)
    n_tr = sum(int((s["kinds"] == "transition_mixed").sum()) for s in test_streams)
    print(f"  Test continuous scan (S9-S10): pure_active={n_pa}, pure_null={n_pn}, transition_mixed={n_tr}")

    mh_dir = MODELS_DIR / "mhealth"
    models_cfg = [
        ("HybridCNNCfC", "dl", mh_dir / "best_hybrid_cnn_cfc.pt"),
        ("TinyHAR", "dl", mh_dir / "phase6a_tinyhar.pt"),
        ("ExtraTrees", "classical", mh_dir / "best_classical_extracted.joblib"),
    ]

    risk_lut = RISK_MAP["mhealth"]
    step_sec = MHEALTH_STEP_SIZE / float(MHEALTH_SAMPLING_HZ)  # 1.28s
    rows: List[Dict[str, Any]] = []

    for m_name, m_fam, ckpt_path in models_cfg:
        val_probs = [
            (_infer_probs_dl(ckpt_path, s["X_raw"]) if m_fam == "dl" else _infer_probs_classical(ckpt_path, s["X_raw"]))
            for s in val_streams
        ]
        tau_val = _select_tau_on_val(val_probs, val_streams)

        test_probs = [
            (_infer_probs_dl(ckpt_path, s["X_raw"]) if m_fam == "dl" else _infer_probs_classical(ckpt_path, s["X_raw"]))
            for s in test_streams
        ]

        for policy in ["raw", "conf_gate", "hysteresis_k3_conf", "hysteresis_k5_conf"]:
            all_y, all_dec, all_kinds, lags = [], [], [], []
            for strm, pr in zip(test_streams, test_probs):
                dec = _apply_stream_policy(pr, policy, tau_val)
                y_s = strm["y_true"]
                k_s = strm["kinds"]
                all_y.append(y_s)
                all_dec.append(dec)
                all_kinds.append(k_s)

                # Compute causal detection lag (sec) on each contiguous pure_active bout
                i = 0
                while i < len(y_s):
                    if k_s[i] == "pure_active":
                        cls_b = y_s[i]
                        j = i
                        while j < len(y_s) and k_s[j] == "pure_active" and y_s[j] == cls_b:
                            j += 1
                        # Find first window in [i, j) correctly predicted as cls_b
                        matched = np.where(dec[i:j] == cls_b)[0]
                        if len(matched) > 0:
                            lags.append(float(matched[0]) * step_sec)
                        i = j
                    else:
                        i += 1

            y_cat = np.concatenate(all_y)
            dec_cat = np.concatenate(all_dec)
            kind_cat = np.concatenate(all_kinds)

            pa_mask = kind_cat == "pure_active"
            non_active_mask = ~pa_mask
            pure_null_mask = kind_cat == "pure_null"

            # On pure_active, rejected (-1) counts as error (penalizes macro-F1 over 12 active classes)
            y_pa = y_cat[pa_mask]
            dec_pa = dec_cat[pa_mask]
            # Map rejected (-1) to a dummy wrong class 99 for f1_score labels=0..11 (zeros precision/recall properly)
            dec_pa_eval = np.where(dec_pa >= 0, dec_pa, 99)
            active_f1 = float(f1_score(y_pa, dec_pa_eval, labels=list(range(12)), average="macro", zero_division=0))

            null_tr_fa = float(np.mean(dec_cat[non_active_mask] >= 0))
            pure_null_fa = float(np.mean(dec_cat[pure_null_mask] >= 0))
            hi_fa = float(
                np.mean([1 if (d >= 0 and risk_lut[int(d)][0] == 2) else 0 for d in dec_cat[non_active_mask]])
            )
            mean_lag = float(np.mean(lags)) if lags else 0.0

            rows.append(
                {
                    "model": m_name,
                    "policy": policy,
                    "val_tau": round(tau_val, 2),
                    "n_pure_active": int(pa_mask.sum()),
                    "n_non_active_null_trans": int(non_active_mask.sum()),
                    "active_macro_f1": round(active_f1, 6),
                    "null_transition_fa_rate": round(null_tr_fa, 6),
                    "pure_null_fa_rate": round(pure_null_fa, 6),
                    "high_risk_fa_on_null": round(hi_fa, 6),
                    "mean_event_lag_sec": round(mean_lag, 4),
                }
            )
            print(
                f"  {m_name:12s} | {policy:18s} (tau={tau_val:.2f}) | active_F1={active_f1:.4f} | "
                f"null+trans_FA={null_tr_fa*100:5.1f}% | high_risk_FA={hi_fa*100:5.1f}% | lag={mean_lag:.2f}s"
            )

    df = pd.DataFrame(rows)
    assert int(df.isna().sum().sum()) == 0
    df.to_csv(OUT_STREAM_CSV, index=False)
    print(f"Saved {OUT_STREAM_CSV} ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# Part 2: 4th External Dataset — UCI HAPT (12 classes incl. 6 Postural Transitions)
# ---------------------------------------------------------------------------
def _load_uci_hapt_bundle(window_size: int = 64, step_size: int = 32) -> Tuple[DatasetBundle, np.ndarray, np.ndarray, np.ndarray]:
    """Load leak-free raw 6-ch UCI HAPT (12 classes) + official 561 tabular split."""
    raw_dir = UCI_HAPT_DIR / "RawData"
    labels_df = pd.read_csv(
        raw_dir / "labels.txt",
        sep=r"\s+",
        header=None,
        names=["exp", "user", "act", "start", "end"],
    )

    train_set = set(UCI_HAR_TRAIN_SUBJECTS)
    val_set = set(UCI_HAR_VAL_SUBJECTS)
    test_set = set(UCI_HAR_TEST_SUBJECTS)
    validate_disjoint_subjects(list(train_set), list(val_set), list(test_set))

    # Cache raw exp/user arrays as we iterate
    exp_cache: Dict[Tuple[int, int], np.ndarray] = {}
    splits_wins: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
    splits_y: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    splits_s: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    for r in labels_df.itertuples(index=False):
        u = int(r.user)
        if u in train_set:
            sp = "train"
        elif u in val_set:
            sp = "val"
        elif u in test_set:
            sp = "test"
        else:
            continue

        key = (int(r.exp), u)
        if key not in exp_cache:
            acc = np.loadtxt(raw_dir / f"acc_exp{r.exp:02d}_user{u:02d}.txt", dtype=np.float32)
            gyro = np.loadtxt(raw_dir / f"gyro_exp{r.exp:02d}_user{u:02d}.txt", dtype=np.float32)
            exp_cache[key] = np.concatenate([acc, gyro], axis=1).astype(np.float32, copy=False)

        sig = exp_cache[key]
        seg = sig[max(0, int(r.start) - 1) : int(r.end)]
        wins, _ = slice_pure_windows_from_block(seg, window_size=window_size, step_size=step_size)
        cls_idx = int(r.act) - 1  # 1..12 -> 0..11
        for w in wins:
            splits_wins[sp].append(w)
            splits_y[sp].append(cls_idx)
            splits_s[sp].append(u)

    del exp_cache

    def _mk(sp: str) -> SplitData:
        return SplitData(
            X=np.stack(splits_wins[sp], axis=0).astype(np.float32, copy=False),
            y=np.asarray(splits_y[sp], dtype=np.int64),
            subjects=np.asarray(splits_s[sp], dtype=np.int64),
            is_pure_window=np.ones(len(splits_y[sp]), dtype=bool),
        )

    tr_sp, va_sp, te_sp = _mk("train"), _mk("val"), _mk("test")
    assert set(np.unique(tr_sp.y)) == set(range(12)), "Missing classes in UCI HAPT train!"
    assert set(np.unique(va_sp.y)) == set(range(12)), "Missing classes in UCI HAPT val!"
    assert set(np.unique(te_sp.y)) == set(range(12)), "Missing classes in UCI HAPT test!"

    scaler = ChannelScaler("standard").fit(tr_sp.X)
    tr_sp.X = scaler.transform(tr_sp.X, inplace=True)
    va_sp.X = scaler.transform(va_sp.X, inplace=True)
    te_sp.X = scaler.transform(te_sp.X, inplace=True)

    bundle = DatasetBundle(
        name="UCI_HAPT_12",
        train=tr_sp,
        val=va_sp,
        test=te_sp,
        channel_names=list(UCI_HAPT_CHANNELS),
        class_names=dict(UCI_HAPT_CLASS_NAMES),
        raw_class_ids=list(range(1, 13)),
        sampling_hz=50,
        window_size=window_size,
        step_size=step_size,
        scaler_type="standard",
        scaler=scaler,
    )

    # Also load official 561 tabular split for reference
    X_tr_561 = np.loadtxt(UCI_HAPT_DIR / "Train" / "X_train.txt", dtype=np.float32)
    y_tr_561 = np.loadtxt(UCI_HAPT_DIR / "Train" / "y_train.txt", dtype=np.int64) - 1
    s_tr_561 = np.loadtxt(UCI_HAPT_DIR / "Train" / "subject_id_train.txt", dtype=np.int64)
    X_te_561 = np.loadtxt(UCI_HAPT_DIR / "Test" / "X_test.txt", dtype=np.float32)
    y_te_561 = np.loadtxt(UCI_HAPT_DIR / "Test" / "y_test.txt", dtype=np.int64) - 1

    return bundle, (X_tr_561, y_tr_561, s_tr_561, X_te_561, y_te_561)


def _hapt_subset_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    overall_f1 = float(f1_score(y_true, y_pred, labels=list(range(12)), average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Subset recall/F1 on Basic 6 (0..5) and Postural Transitions 6 (6..11)
    rec_all = recall_score(y_true, y_pred, labels=list(range(12)), average=None, zero_division=0)
    f1_all = f1_score(y_true, y_pred, labels=list(range(12)), average=None, zero_division=0)

    basic_f1 = float(np.mean(f1_all[:6]))
    trans_f1 = float(np.mean(f1_all[6:]))
    trans_min_rec = float(np.min(rec_all[6:]))
    return {
        "macro_f1": overall_f1,
        "balanced_accuracy": bal_acc,
        "basic6_macro_f1": basic_f1,
        "transition6_macro_f1": trans_f1,
        "transition6_min_recall": trans_min_rec,
    }


def run_uci_hapt_external() -> pd.DataFrame:
    print("\n" + "=" * 92)
    print("PHASE 6D PART 2: 4TH EXTERNAL DATASET — UCI HAPT (12 Classes incl. 6 Postural Transitions)")
    print("=" * 92)

    bundle, tab_tuple = _load_uci_hapt_bundle(window_size=64, step_size=32)
    X_tr_561, y_tr_561, s_tr_561, X_te_561, y_te_561 = tab_tuple
    raw_pool = np.ascontiguousarray(bundle.test.X[:300] * bundle.scaler.scale_ + bundle.scaler.center_, dtype=np.float32)

    print(
        f"  Pure 64-sample windows (50Hz, 1.28s): Train={len(bundle.train.X)}, Val={len(bundle.val.X)}, Test={len(bundle.test.X)} | All 12 classes verified"
    )

    rows: List[Dict[str, Any]] = []

    # 1. Extracted-feature Classical ML (ExtraTrees, LinearSVC)
    F_tr = extract_window_features(bundle.train.X)
    F_va = extract_window_features(bundle.val.X)
    F_te = extract_window_features(bundle.test.X)
    feat_sc = ChannelScaler("standard").fit(F_tr)
    F_tr = feat_sc.transform(F_tr, inplace=True)
    F_va = feat_sc.transform(F_va, inplace=True)
    F_te = feat_sc.transform(F_te, inplace=True)

    cw_dict = to_sklearn_class_weight(
        compute_class_weights(bundle.train.y, 12, strategy="effective_number", beta=0.999)
    )
    for m_name in ["ExtraTrees", "LinearSVC"]:
        clf = build_classical_model(m_name, class_weight_dict=cw_dict, seed=RANDOM_SEED)
        clf.fit(F_tr, bundle.train.y)
        val_pred = clf.predict(F_va)
        te_pred = clf.predict(F_te)
        val_f1 = float(f1_score(bundle.val.y, val_pred, labels=list(range(12)), average="macro", zero_division=0))
        sub_m = _hapt_subset_metrics(bundle.test.y, te_pred)
        lat = measure_classical_latency(clf, signal_scaler=bundle.scaler, feat_scaler=feat_sc, X_raw_pool=raw_pool, use_extractor=True)
        rows.append(
            {
                "dataset": "UCI_HAPT_12",
                "model": m_name,
                "representation": "extracted_features (64x6)",
                "val_macro_f1": round(val_f1, 6),
                "macro_f1": round(sub_m["macro_f1"], 6),
                "balanced_accuracy": round(sub_m["balanced_accuracy"], 6),
                "basic6_macro_f1": round(sub_m["basic6_macro_f1"], 6),
                "transition6_macro_f1": round(sub_m["transition6_macro_f1"], 6),
                "transition6_min_recall": round(sub_m["transition6_min_recall"], 6),
                "latency_e2e_p50_ms": round(lat["latency_e2e_p50_ms"], 4),
                "num_params": count_classical_params(clf),
                "model_size_kb": round(classical_model_size_kb(clf), 2),
            }
        )
        print(
            f"  [Classical] {m_name:12s} | val={val_f1:.4f} | 12cls_F1={sub_m['macro_f1']:.4f} | "
            f"Basic6={sub_m['basic6_macro_f1']:.4f} | Trans6={sub_m['transition6_macro_f1']:.4f} | "
            f"e2e_p50={lat['latency_e2e_p50_ms']:.3f}ms"
        )

    # 2. Official 561-feature LinearSVC reference
    tr561_mask = np.isin(s_tr_561, UCI_HAR_TRAIN_SUBJECTS)
    va561_mask = np.isin(s_tr_561, UCI_HAR_VAL_SUBJECTS)
    sc561 = ChannelScaler("standard").fit(X_tr_561[tr561_mask])
    X561_tr = sc561.transform(X_tr_561[tr561_mask])
    X561_va = sc561.transform(X_tr_561[va561_mask])
    X561_te = sc561.transform(X_te_561)
    cw_561 = to_sklearn_class_weight(
        compute_class_weights(y_tr_561[tr561_mask], 12, strategy="effective_number", beta=0.999)
    )
    svc561 = build_classical_model("LinearSVC", class_weight_dict=cw_561, seed=RANDOM_SEED)
    svc561.fit(X561_tr, y_tr_561[tr561_mask])
    val561_f1 = float(f1_score(y_tr_561[va561_mask], svc561.predict(X561_va), labels=list(range(12)), average="macro", zero_division=0))
    sub561 = _hapt_subset_metrics(y_te_561, svc561.predict(X561_te))
    lat561 = measure_classical_latency(svc561, signal_scaler=None, feat_scaler=sc561, X_raw_pool=X_te_561[:300], use_extractor=False)
    rows.append(
        {
            "dataset": "UCI_HAPT_12",
            "model": "LinearSVC (561)",
            "representation": "official_561_tabular (128x9)",
            "val_macro_f1": round(val561_f1, 6),
            "macro_f1": round(sub561["macro_f1"], 6),
            "balanced_accuracy": round(sub561["balanced_accuracy"], 6),
            "basic6_macro_f1": round(sub561["basic6_macro_f1"], 6),
            "transition6_macro_f1": round(sub561["transition6_macro_f1"], 6),
            "transition6_min_recall": round(sub561["transition6_min_recall"], 6),
            "latency_e2e_p50_ms": round(lat561["latency_e2e_p50_ms"], 4),
            "num_params": count_classical_params(svc561),
            "model_size_kb": round(classical_model_size_kb(svc561), 2),
        }
    )
    print(
        f"  [Official561] LinearSVC    | val={val561_f1:.4f} | 12cls_F1={sub561['macro_f1']:.4f} | "
        f"Basic6={sub561['basic6_macro_f1']:.4f} | Trans6={sub561['transition6_macro_f1']:.4f} | "
        f"e2e_p50={lat561['latency_e2e_p50_ms']:.3f}ms"
    )

    # 3. PyTorch End-to-End Models: HybridCNNCfC & TinyHAR
    for dl_name, dl_cls, dl_kwargs in [
        ("HybridCNNCfC", HybridCNNCfC, {"in_channels": 6, "num_classes": 12, "cfc_units": 48, "cfc_out": 24, "dropout": 0.2, "seed": RANDOM_SEED}),
        ("TinyHAR", TinyHAR, {"in_channels": 6, "num_classes": 12, "filter_num": 16, "dropout": 0.2}),
    ]:
        print(f"\n  -> Training {dl_name} on UCI HAPT RawData (64x6, effective_number)...")
        set_seed(RANDOM_SEED, num_threads=4)
        model, tr_info = train_torch_model(
            dl_cls(**dl_kwargs),
            bundle.train,
            bundle.val,
            num_classes=12,
            weight_strategy="effective_number",
            epochs=30,
            batch_size=128,
            lr=2e-3,
            patience=7,
            seed=RANDOM_SEED,
        )
        te_pred = predict_torch(model, bundle.test.X, batch_size=256)
        sub_dl = _hapt_subset_metrics(bundle.test.y, te_pred)
        lat_dl = measure_torch_latency(model, bundle.scaler, raw_pool)
        rows.append(
            {
                "dataset": "UCI_HAPT_12",
                "model": dl_name,
                "representation": "raw_timeseries (64x6)",
                "val_macro_f1": round(float(tr_info["best_val_macro_f1"]), 6),
                "macro_f1": round(sub_dl["macro_f1"], 6),
                "balanced_accuracy": round(sub_dl["balanced_accuracy"], 6),
                "basic6_macro_f1": round(sub_dl["basic6_macro_f1"], 6),
                "transition6_macro_f1": round(sub_dl["transition6_macro_f1"], 6),
                "transition6_min_recall": round(sub_dl["transition6_min_recall"], 6),
                "latency_e2e_p50_ms": round(lat_dl["latency_e2e_p50_ms"], 4),
                "num_params": count_torch_params(model),
                "model_size_kb": round(torch_model_size_kb(model), 2),
            }
        )
        print(
            f"  [DL] {dl_name:12s} | val={tr_info['best_val_macro_f1']:.4f} | 12cls_F1={sub_dl['macro_f1']:.4f} | "
            f"Basic6={sub_dl['basic6_macro_f1']:.4f} | Trans6={sub_dl['transition6_macro_f1']:.4f} | "
            f"e2e_p50={lat_dl['latency_e2e_p50_ms']:.3f}ms"
        )
        del model
        gc.collect()

    df = pd.DataFrame(rows)
    assert int(df.isna().sum().sum()) == 0
    df.to_csv(OUT_EXT_CSV, index=False)
    print(f"\nSaved {OUT_EXT_CSV} ({len(df)} rows)")
    return df


def plot_phase6d(df_stream: pd.DataFrame, df_ext: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 6.2))

    # Left: Continuous Stream Null/Transition False Alarm Reduction vs Active F1
    ax0 = axes[0]
    pol_order = ["raw", "conf_gate", "hysteresis_k3_conf", "hysteresis_k5_conf"]
    sns.barplot(
        data=df_stream,
        x="policy",
        y="null_transition_fa_rate",
        hue="model",
        order=pol_order,
        palette={"HybridCNNCfC": "#1D4ED8", "TinyHAR": "#334155", "ExtraTrees": "#0F766E"},
        edgecolor="black",
        linewidth=0.6,
        ax=ax0,
    )
    ax0.set_title("mHealth Continuous Stream (S9-S10 + Null/Trans): False Alarm Rate", fontweight="bold", pad=10)
    ax0.set_xlabel("Causal Post-Processing Policy")
    ax0.set_ylabel("Null / Transition False Alarm Rate (fraction)")
    ax0.set_ylim(0.0, 1.12)
    ax0.grid(axis="y", linestyle="--", alpha=0.45)
    for container in ax0.containers:
        ax0.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    # Right: UCI HAPT (12-Class External Validation: Basic 6 vs Postural Transitions 6)
    ax1 = axes[1]
    melted = df_ext.melt(
        id_vars=["model"],
        value_vars=["macro_f1", "basic6_macro_f1", "transition6_macro_f1"],
        var_name="Subset",
        value_name="Macro-F1",
    )
    melted["Subset"] = melted["Subset"].map(
        {
            "macro_f1": "All 12 Classes",
            "basic6_macro_f1": "Basic 6 Activities",
            "transition6_macro_f1": "6 Postural Transitions",
        }
    )
    sns.barplot(
        data=melted,
        x="model",
        y="Macro-F1",
        hue="Subset",
        palette=["#1D4ED8", "#0F766E", "#B45309"],
        edgecolor="black",
        linewidth=0.6,
        ax=ax1,
    )
    ax1.set_title("External Dataset #4: UCI HAPT (12 Classes incl. Postural Transitions)", fontweight="bold", pad=10)
    ax1.set_xlabel("Model (Subject-Disjoint Held-Out 9 Test Users)")
    ax1.set_ylabel("Macro-F1")
    ax1.set_ylim(0.40, 1.05)
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.3f", fontsize=7.0, padding=2, rotation=90)

    fig.suptitle("Phase 6D: Real-Time Unsegmented Stream Decoding & External UCI HAPT Transition Benchmark", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_fig = FIGURES_DIR / "phase6d_stream_and_external.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    configure_runtime()
    set_seed(RANDOM_SEED, num_threads=4)
    df_stream = run_continuous_stream_eval()
    df_ext = run_uci_hapt_external()
    plot_phase6d(df_stream, df_ext)


if __name__ == "__main__":
    main()
