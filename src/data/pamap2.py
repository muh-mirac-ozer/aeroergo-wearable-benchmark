"""Leak-free PAMAP2 Protocol loader (27 clean IMU channels + optional causal HR ablation)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    PAMAP2_ACTIVITY_COL,
    PAMAP2_CLASS_NAMES,
    PAMAP2_DIR,
    PAMAP2_EXCLUDED_SUBJECTS,
    PAMAP2_EXCLUDED_SUBSETS,
    PAMAP2_HR_COL,
    PAMAP2_IMU_CHANNELS,
    PAMAP2_IMU_COL_INDICES,
    PAMAP2_MAX_DT_SEC,
    PAMAP2_MAX_IMU_INTERP_GAP,
    PAMAP2_RAW_CLASS_IDS,
    PAMAP2_SAMPLING_HZ,
    PAMAP2_STEP_SIZE,
    PAMAP2_TEST_SUBJECTS,
    PAMAP2_TIMESTAMP_COL,
    PAMAP2_TRAIN_SUBJECTS,
    PAMAP2_VAL_SUBJECTS,
    PAMAP2_WINDOW_SIZE,
)
from src.data.base import (
    ChannelScaler,
    DatasetBundle,
    SplitData,
    extract_pure_contiguous_blocks,
    slice_pure_windows_from_block,
    validate_disjoint_subjects,
)


def _interpolate_imu_block(imu_block: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolate strictly internal short gaps inside a single pure activity block."""
    if not np.isnan(imu_block).any():
        return imu_block
    return (
        pd.DataFrame(imu_block)
        .interpolate(method="linear", limit=max_gap, limit_area="inside")
        .to_numpy(dtype=np.float32)
    )


def _extract_subject_blocks(
    protocol_dir: Path,
    subject_id: int,
    include_heart_rate: bool,
    max_imu_interp_gap: int,
    valid_labels: set[int],
) -> Tuple[List[Tuple[int, int, np.ndarray, Optional[np.ndarray]]], int, int]:
    """Read one PAMAP2 subject file with usecols and extract pure contiguous activity blocks."""
    file_path = protocol_dir / f"subject{subject_id}.dat"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing PAMAP2 Protocol file: {file_path}")

    usecols = [PAMAP2_TIMESTAMP_COL, PAMAP2_ACTIVITY_COL]
    if include_heart_rate:
        usecols.append(PAMAP2_HR_COL)
    usecols.extend(PAMAP2_IMU_COL_INDICES)

    df = pd.read_csv(file_path, sep=r"\s+", header=None, usecols=usecols)
    timestamps = df[PAMAP2_TIMESTAMP_COL].to_numpy(dtype=np.float64)
    raw_labels = df[PAMAP2_ACTIVITY_COL].to_numpy(dtype=np.int64)
    imu_all = df[PAMAP2_IMU_COL_INDICES].to_numpy(dtype=np.float32)
    hr_all = df[PAMAP2_HR_COL].to_numpy(dtype=np.float32) if include_heart_rate else None
    del df

    null_rows = int((raw_labels == 0).sum())
    blocks = extract_pure_contiguous_blocks(
        labels=raw_labels,
        exclude_label=0,
        valid_labels=valid_labels,
        timestamps=timestamps,
        max_dt=PAMAP2_MAX_DT_SEC,
    )

    prepared_blocks: List[Tuple[int, int, np.ndarray, Optional[np.ndarray]]] = []
    for start, end, raw_lbl in blocks:
        imu_blk = _interpolate_imu_block(imu_all[start:end], max_gap=max_imu_interp_gap)
        hr_blk = hr_all[start:end].copy() if hr_all is not None else None
        prepared_blocks.append((int(subject_id), raw_lbl, imu_blk, hr_blk))

    return prepared_blocks, len(blocks), null_rows


def _windows_from_blocks(
    blocks: List[Tuple[int, int, np.ndarray, Optional[np.ndarray]]],
    window_size: int,
    step_size: int,
    label_to_idx: Dict[int, int],
    include_heart_rate: bool,
    train_hr_median: Optional[float],
) -> Tuple[SplitData, int]:
    windows_all: List[np.ndarray] = []
    labels_all: List[int] = []
    subjects_all: List[int] = []
    dropped_invalid = 0

    for sid, raw_lbl, imu_blk, hr_blk in blocks:
        if include_heart_rate:
            assert hr_blk is not None and train_hr_median is not None
            hr_filled = (
                pd.Series(hr_blk)
                .ffill()
                .fillna(train_hr_median)
                .to_numpy(dtype=np.float32)[:, None]
            )
            block_arr = np.concatenate([hr_filled, imu_blk], axis=1)
        else:
            block_arr = imu_blk

        blk_wins, blk_dropped = slice_pure_windows_from_block(
            block_arr, window_size=window_size, step_size=step_size
        )
        dropped_invalid += blk_dropped
        mapped_lbl = label_to_idx[raw_lbl]
        for win in blk_wins:
            windows_all.append(win)
            labels_all.append(mapped_lbl)
            subjects_all.append(sid)

    if not windows_all:
        raise ValueError("No valid pure windows extracted from PAMAP2 blocks.")

    split = SplitData(
        X=np.stack(windows_all, axis=0).astype(np.float32, copy=False),
        y=np.asarray(labels_all, dtype=np.int64),
        subjects=np.asarray(subjects_all, dtype=np.int64),
        is_pure_window=np.ones(len(labels_all), dtype=bool),
    )
    return split, dropped_invalid


def load_pamap2(
    data_dir: Path = PAMAP2_DIR,
    window_size: int = PAMAP2_WINDOW_SIZE,
    step_size: int = PAMAP2_STEP_SIZE,
    scaler_type: str = "standard",
    include_heart_rate: bool = False,
    max_imu_interp_gap: int = PAMAP2_MAX_IMU_INTERP_GAP,
    train_subjects: Sequence[int] = PAMAP2_TRAIN_SUBJECTS,
    val_subjects: Sequence[int] = PAMAP2_VAL_SUBJECTS,
    test_subjects: Sequence[int] = PAMAP2_TEST_SUBJECTS,
) -> DatasetBundle:
    """Load PAMAP2 Protocol (subjects 101..108) with zero leakage and pure block windowing."""
    validate_disjoint_subjects(train_subjects, val_subjects, test_subjects)
    all_requested = set(train_subjects) | set(val_subjects) | set(test_subjects)
    excluded_overlap = all_requested & set(PAMAP2_EXCLUDED_SUBJECTS)
    if excluded_overlap:
        raise ValueError(
            f"Excluded single-class subject(s) {sorted(excluded_overlap)} must not appear in splits."
        )

    protocol_dir = Path(data_dir) / "Protocol"
    label_to_idx = {raw_id: idx for idx, raw_id in enumerate(PAMAP2_RAW_CLASS_IDS)}
    valid_labels = set(label_to_idx.keys())

    # 1. Extract train blocks first so optional HR median is fit strictly on train active rows.
    train_blocks: List[Tuple[int, int, np.ndarray, Optional[np.ndarray]]] = []
    tr_block_count, tr_null_rows = 0, 0
    train_hr_samples: List[np.ndarray] = []

    for sid in train_subjects:
        s_blocks, n_blk, n_null = _extract_subject_blocks(
            protocol_dir, sid, include_heart_rate, max_imu_interp_gap, valid_labels
        )
        train_blocks.extend(s_blocks)
        tr_block_count += n_blk
        tr_null_rows += n_null
        if include_heart_rate:
            for _, _, _, hr_blk in s_blocks:
                if hr_blk is not None:
                    valid_hr = hr_blk[np.isfinite(hr_blk)]
                    if len(valid_hr) > 0:
                        train_hr_samples.append(valid_hr)

    train_hr_median: Optional[float] = None
    if include_heart_rate:
        if not train_hr_samples:
            raise ValueError("No valid heart_rate samples found in PAMAP2 training subjects.")
        train_hr_median = float(np.median(np.concatenate(train_hr_samples)))
        del train_hr_samples

    train_split, tr_dropped = _windows_from_blocks(
        train_blocks, window_size, step_size, label_to_idx, include_heart_rate, train_hr_median
    )
    del train_blocks

    def _process_eval_split(sids: Sequence[int]) -> tuple[SplitData, int, int, int]:
        eval_blocks: List[Tuple[int, int, np.ndarray, Optional[np.ndarray]]] = []
        n_blk_tot, n_null_tot = 0, 0
        for sid in sids:
            s_blocks, n_blk, n_null = _extract_subject_blocks(
                protocol_dir, sid, include_heart_rate, max_imu_interp_gap, valid_labels
            )
            eval_blocks.extend(s_blocks)
            n_blk_tot += n_blk
            n_null_tot += n_null
        split_data, n_drop = _windows_from_blocks(
            eval_blocks, window_size, step_size, label_to_idx, include_heart_rate, train_hr_median
        )
        del eval_blocks
        return split_data, n_blk_tot, n_null_tot, n_drop

    val_split, va_block_count, va_null_rows, va_dropped = _process_eval_split(val_subjects)
    test_split, te_block_count, te_null_rows, te_dropped = _process_eval_split(test_subjects)

    scaler = ChannelScaler(scaler_type=scaler_type).fit(train_split.X)
    train_split.X = scaler.transform(train_split.X, inplace=True)
    val_split.X = scaler.transform(val_split.X, inplace=True)
    test_split.X = scaler.transform(test_split.X, inplace=True)

    channel_names = (["heart_rate"] if include_heart_rate else []) + list(PAMAP2_IMU_CHANNELS)

    return DatasetBundle(
        name="PAMAP2_Protocol",
        train=train_split,
        val=val_split,
        test=test_split,
        channel_names=channel_names,
        class_names=dict(PAMAP2_CLASS_NAMES),
        raw_class_ids=list(PAMAP2_RAW_CLASS_IDS),
        sampling_hz=PAMAP2_SAMPLING_HZ,
        window_size=window_size,
        step_size=step_size,
        scaler_type=scaler_type,
        scaler=scaler,
        tabular_scaler=None,
        metadata={
            "excluded_subsets": list(PAMAP2_EXCLUDED_SUBSETS),
            "excluded_subjects": list(PAMAP2_EXCLUDED_SUBJECTS),
            "include_heart_rate": include_heart_rate,
            "train_hr_median": train_hr_median,
            "max_imu_interp_gap": max_imu_interp_gap,
            "contiguous_blocks_per_split": {
                "train": tr_block_count,
                "val": va_block_count,
                "test": te_block_count,
            },
            "null_rows_excluded_per_split": {
                "train": tr_null_rows,
                "val": va_null_rows,
                "test": te_null_rows,
            },
            "dropped_nan_windows_per_split": {
                "train": tr_dropped,
                "val": va_dropped,
                "test": te_dropped,
            },
        },
    )
