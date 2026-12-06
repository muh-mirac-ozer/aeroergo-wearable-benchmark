"""Automated Phase 2 verification suite for zero-leakage preprocessing and weighting."""

from __future__ import annotations

import numpy as np

from src.config import configure_runtime
from src.data import (
    DatasetBundle,
    WEIGHT_STRATEGIES,
    compute_class_weights,
    load_mhealth,
    load_pamap2,
    load_uci_har,
)


def _tensor_mb(arr: np.ndarray) -> float:
    return arr.nbytes / (1024.0 * 1024.0)


def _verify_bundle(bundle: DatasetBundle) -> None:
    print("\n" + "=" * 88)
    print(f"DATASET VERIFICATION: {bundle.name} | scaler={bundle.scaler_type} | Hz={bundle.sampling_hz} | W={bundle.window_size} | S={bundle.step_size}")
    print("=" * 88)

    tr_s = set(np.unique(bundle.train.subjects).tolist())
    va_s = set(np.unique(bundle.val.subjects).tolist())
    te_s = set(np.unique(bundle.test.subjects).tolist())

    inter_tr_va = tr_s & va_s
    inter_tr_te = tr_s & te_s
    inter_va_te = va_s & te_s
    assert not inter_tr_va and not inter_tr_te and not inter_va_te, (
        f"Subject overlap found: tr∩va={inter_tr_va}, tr∩te={inter_tr_te}, va∩te={inter_va_te}"
    )

    print(f"Subjects | train({len(tr_s)}): {sorted(tr_s)}")
    print(f"         | val({len(va_s)}):   {sorted(va_s)}")
    print(f"         | test({len(te_s)}):  {sorted(te_s)}")
    print(
        f"Subject intersections: train∩val={len(inter_tr_va)}, "
        f"train∩test={len(inter_tr_te)}, val∩test={len(inter_va_te)} -> PASS (0)"
    )

    k = bundle.num_classes
    expected_labels = set(range(k))
    for split_name, split in [("train", bundle.train), ("val", bundle.val), ("test", bundle.test)]:
        assert split.X.dtype == np.float32, f"{split_name}.X dtype is {split.X.dtype}, expected float32"
        assert split.y.dtype == np.int64, f"{split_name}.y dtype is {split.y.dtype}, expected int64"
        assert split.X.ndim == 3 and split.X.shape[1:] == (bundle.window_size, len(bundle.channel_names))
        nans = int(np.isnan(split.X).sum())
        infs = int(np.isinf(split.X).sum())
        assert nans == 0 and infs == 0, f"{split_name} has NaN={nans}, Inf={infs}"
        assert bool(split.is_pure_window.all()), f"{split_name} contains impure windows!"
        unique_y = set(np.unique(split.y).tolist())
        assert unique_y == expected_labels, (
            f"{split_name} labels {sorted(unique_y)} != expected 0..{k - 1}"
        )
        tab_info = ""
        if split.X_tabular is not None:
            assert split.X_tabular.dtype == np.float32
            assert np.isfinite(split.X_tabular).all()
            tab_info = f" | X_tabular={split.X_tabular.shape} ({_tensor_mb(split.X_tabular):.2f} MB)"
        print(
            f"  [{split_name:5s}] X={split.X.shape} ({split.X.dtype}, {_tensor_mb(split.X):.2f} MB)"
            f"{tab_info} | NaN=0 | Inf=0 | pure=100.0% | labels=0..{k-1}"
        )

    # Leak-free scaler check: train channel centers/scales vs test channel centers/scales
    # Accumulate reductions in float64 to avoid float32 summation drift on >2M elements.
    tr_ch_mean = bundle.train.X.mean(axis=(0, 1), dtype=np.float64)
    tr_ch_std = bundle.train.X.std(axis=(0, 1), dtype=np.float64)
    te_ch_mean = bundle.test.X.mean(axis=(0, 1), dtype=np.float64)
    te_ch_std = bundle.test.X.std(axis=(0, 1), dtype=np.float64)
    if bundle.scaler_type == "standard":
        assert np.allclose(tr_ch_mean, 0.0, atol=1e-4), f"Train mean not ~0: {tr_ch_mean}"
        assert np.allclose(tr_ch_std, 1.0, atol=1e-4), f"Train std not ~1: {tr_ch_std}"
    elif bundle.scaler_type == "robust":
        tr_ch_med = np.median(bundle.train.X, axis=(0, 1))
        assert np.allclose(tr_ch_med, 0.0, atol=1e-4), f"Train median not ~0: {tr_ch_med}"

    print(
        f"Scaler check ({bundle.scaler_type}): "
        f"train mean=[{tr_ch_mean.min():.4f}, {tr_ch_mean.max():.4f}], std=[{tr_ch_std.min():.4f}, {tr_ch_std.max():.4f}] | "
        f"test mean=[{te_ch_mean.min():.4f}, {te_ch_mean.max():.4f}], std=[{te_ch_std.min():.4f}, {te_ch_std.max():.4f}]"
    )
    print(f"Metadata: {bundle.metadata}")

    # Class distribution table
    tr_cnt = np.bincount(bundle.train.y, minlength=k)
    va_cnt = np.bincount(bundle.val.y, minlength=k)
    te_cnt = np.bincount(bundle.test.y, minlength=k)
    tot_cnt = tr_cnt + va_cnt + te_cnt
    tr_tot = int(tr_cnt.sum())

    print("\nClass Window Distribution:")
    print(f"{'Idx':>3} | {'Class Name':<28} | {'Train':>7} | {'Val':>7} | {'Test':>7} | {'Total':>7} | {'Train %':>7}")
    print("-" * 80)
    for idx in range(k):
        pct = 100.0 * tr_cnt[idx] / tr_tot
        print(
            f"{idx:>3} | {bundle.class_names[idx]:<28} | {tr_cnt[idx]:>7} | {va_cnt[idx]:>7} | "
            f"{te_cnt[idx]:>7} | {tot_cnt[idx]:>7} | {pct:>6.2f}%"
        )
    print("-" * 80)
    print(f"{'SUM':>3} | {'All Active Classes':<28} | {tr_tot:>7} | {int(va_cnt.sum()):>7} | {int(te_cnt.sum()):>7} | {int(tot_cnt.sum()):>7} | {'100.00%':>7}")

    # Class weights verification
    print("\nClass Weight Strategies (computed strictly on train.y):")
    for strat in WEIGHT_STRATEGIES:
        w = compute_class_weights(bundle.train.y, num_classes=k, strategy=strat, beta=0.999)
        w_mean = float(w.mean())
        assert abs(w_mean - 1.0) < 1e-5, f"{strat} weight mean {w_mean} != 1.0"
        assert np.all(w > 0.0)
        print(
            f"  - {strat:<16s}: mean={w_mean:.6f} | min={float(w.min()):.4f} | "
            f"max={float(w.max()):.4f} | max/min={float(w.max()/w.min()):.2f}x"
        )


def main() -> None:
    configure_runtime()

    # 1. Standard pipeline verification across all 3 datasets
    uci = load_uci_har(scaler_type="standard", include_tabular=True)
    _verify_bundle(uci)
    del uci

    mh_std = load_mhealth(scaler_type="standard")
    _verify_bundle(mh_std)
    del mh_std

    pamap_std = load_pamap2(scaler_type="standard", include_heart_rate=False)
    _verify_bundle(pamap_std)
    del pamap_std

    # 2. Additional user-mandated option checks: RobustScaler & PAMAP2 HR ablation
    mh_rob = load_mhealth(scaler_type="robust")
    _verify_bundle(mh_rob)
    del mh_rob

    pamap_rob = load_pamap2(scaler_type="robust", include_heart_rate=False)
    _verify_bundle(pamap_rob)
    del pamap_rob

    pamap_hr = load_pamap2(scaler_type="standard", include_heart_rate=True)
    assert len(pamap_hr.channel_names) == 28 and pamap_hr.channel_names[0] == "heart_rate"
    assert pamap_hr.metadata["train_hr_median"] is not None
    _verify_bundle(pamap_hr)
    del pamap_hr

    print("\n" + "#" * 88)
    print("ALL PHASE 2 PIPELINE VALIDATION CHECKS PASSED (0 OVERLAP, 0 NAN, 100% PURE, WEIGHT MEAN=1.0)")
    print("#" * 88)


if __name__ == "__main__":
    main()
