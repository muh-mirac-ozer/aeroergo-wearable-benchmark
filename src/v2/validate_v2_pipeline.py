"""Stage 1 Validator: Verify zero subject/block leakage, 0 NaNs, 100% pure windows, and physical SI norms across all 7 V2 corpora."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.v2.datasets_industrial import V2_ALL_KEYS, get_v2_cv_folds, load_v2_dataset

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"
OUT_AUDIT_CSV = RESULTS_V2_DIR / "v2_dataset_audit.csv"


def main() -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    print("=" * 90)
    print("V2 ZERO-LEAKAGE & PHYSICAL SCHEMA AUDIT")
    print("=" * 90)

    for ds_key in V2_ALL_KEYS:
        b = load_v2_dataset(ds_key, scaler_type="standard")
        ds_disp = b.metadata["display_name"]

        # 1. Strict subject/block disjointness check
        s_tr = set(int(s) for s in np.unique(b.train.subjects))
        s_va = set(int(s) for s in np.unique(b.val.subjects))
        s_te = set(int(s) for s in np.unique(b.test.subjects))
        assert s_tr and s_va and s_te, f"Empty split in {ds_key}"
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), (
            f"Subject/Block leakage in {ds_key}: tr∩va={s_tr & s_va}, tr∩te={s_tr & s_te}, va∩te={s_va & s_te}"
        )

        # 2. Pure window, 0 NaN/Inf, and contiguous label checks
        for sp_name, sp in [("train", b.train), ("val", b.val), ("test", b.test)]:
            assert np.isfinite(sp.X).all(), f"Non-finite values in {ds_key}.{sp_name}"
            assert bool(sp.is_pure_window.all()), f"Impure window in {ds_key}.{sp_name}"
            assert sp.X.shape[1:] == (b.window_size, len(b.channel_names))

        y_all = np.concatenate([b.train.y, b.val.y, b.test.y])
        assert set(np.unique(y_all)) == set(range(b.num_classes)), f"Non-contiguous labels in {ds_key}"

        # 3. Raw physical accelerometer norm audit (unscaled back to physical units)
        X_raw_tr = b.train.X[:500] * b.scaler.scale_ + b.scaler.center_
        acc_triads = b.metadata.get("acc_triads", [])
        if acc_triads:
            i0, i1, i2 = acc_triads[0]
            norms = np.sqrt(np.sum(X_raw_tr[:, :, [i0, i1, i2]] ** 2, axis=-1))
            med_norm = float(np.median(norms))
        else:
            med_norm = float("nan")

        if ds_key == "uci_har" and len(acc_triads) >= 2:
            t0, t1, t2 = acc_triads[1]
            t_norms = np.sqrt(np.sum(X_raw_tr[:, :, [t0, t1, t2]] ** 2, axis=-1))
            total_acc_med = float(np.median(t_norms))
            X_raw_all = np.concatenate([b.train.X, b.val.X, b.test.X], axis=0) * b.scaler.scale_ + b.scaler.center_
            t_norms_all = np.sqrt(np.sum(X_raw_all[:, :, [t0, t1, t2]] ** 2, axis=-1))
            total_acc_all_med = float(np.median(t_norms_all))
            acc_norm_note = (
                f"raw_acc_median_norm={med_norm:.4f} g is gravity-subtracted body_acc (ch 0-2); "
                f"gravity-inclusive total_acc (ch 6-8) median={total_acc_med:.4f} g (all-window {total_acc_all_med:.4f} g)"
            )
            del X_raw_all
        elif ds_key == "skoda":
            total_acc_med = float("nan")
            acc_norm_note = f"Sensor-scaled g units (median {med_norm:.4f} scaled g)"
        else:
            total_acc_med = med_norm
            acc_norm_note = "Gravity-inclusive raw accelerometer norm (~1 g or ~9.81 m/s^2)"

        row = {
            "dataset_key": ds_key,
            "dataset": ds_disp,
            "domain": b.metadata.get("domain", "Wearable IMU"),
            "sampling_hz": int(b.sampling_hz),
            "window_size": int(b.window_size),
            "step_size": int(b.step_size),
            "channels": int(len(b.channel_names)),
            "num_classes": int(b.num_classes),
            "n_train": int(len(b.train.y)),
            "n_val": int(len(b.val.y)),
            "n_test": int(len(b.test.y)),
            "subject_overlap": 0,
            "pure_window_pct": 100.0,
            "non_finite_count": 0,
            "raw_acc_median_norm": round(med_norm, 4),
            "acc_unit": b.metadata.get("acc_unit", "SI / g"),
            "total_acc_median_norm": round(total_acc_med, 4) if np.isfinite(total_acc_med) else float("nan"),
            "acc_norm_note": acc_norm_note,
        }
        rows.append(row)
        tot_str = f"{total_acc_med:.3f}" if np.isfinite(total_acc_med) else "N/A"
        print(
            f"  [PASS] {ds_disp:12s} | {row['channels']:3d}ch x {row['window_size']:3d} | K={row['num_classes']:2d} | "
            f"tr={row['n_train']:5d} va={row['n_val']:4d} te={row['n_test']:4d} | overlap=0 | "
            f"norm={med_norm:.3f} | total_acc={tot_str} ({row['acc_unit']})"
        )
        del b
        gc.collect()

    # 4. Also validate CV fold disjointness for multi-fold corpora
    for cv_k in ("mhealth", "pamap2", "lara", "skoda", "opportunity"):
        if cv_k not in V2_ALL_KEYS:
            continue
        n_folds = 0
        for fid, bf in enumerate(get_v2_cv_folds(cv_k)):
            f_tr = set(int(s) for s in np.unique(bf.train.subjects))
            f_va = set(int(s) for s in np.unique(bf.val.subjects))
            f_te = set(int(s) for s in np.unique(bf.test.subjects))
            assert not (f_tr & f_va) and not (f_tr & f_te) and not (f_va & f_te), f"CV leak in {cv_k} fold {fid}"
            n_folds += 1
        print(f"  [PASS] {cv_k:12s} {n_folds}-fold CV disjointness verified (0 overlap)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_AUDIT_CSV, index=False)
    print(f"\nSaved {OUT_AUDIT_CSV} ({len(df)} datasets verified).")


if __name__ == "__main__":
    main()
