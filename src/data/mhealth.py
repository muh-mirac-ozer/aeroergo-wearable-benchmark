"""Leak-free mHealth dataset loader with verified 23-channel schema and pure block windowing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.config import (
    MHEALTH_CHANNELS,
    MHEALTH_CLASS_NAMES,
    MHEALTH_DIR,
    MHEALTH_RAW_CLASS_IDS,
    MHEALTH_SAMPLING_HZ,
    MHEALTH_STEP_SIZE,
    MHEALTH_TEST_SUBJECTS,
    MHEALTH_TRAIN_SUBJECTS,
    MHEALTH_VAL_SUBJECTS,
    MHEALTH_WINDOW_SIZE,
)
from src.data.base import (
    ChannelScaler,
    DatasetBundle,
    SplitData,
    extract_pure_contiguous_blocks,
    slice_pure_windows_from_block,
    validate_disjoint_subjects,
)


def _build_mhealth_split(
    base_dir: Path,
    subject_ids: Sequence[int],
    window_size: int,
    step_size: int,
    label_to_idx: Dict[int, int],
) -> tuple[SplitData, Dict[str, int]]:
    windows_all: List[np.ndarray] = []
    labels_all: List[int] = []
    subjects_all: List[int] = []

    valid_labels = set(label_to_idx.keys())
    total_blocks = 0
    total_null_rows = 0
    dropped_invalid = 0

    for sid in subject_ids:
        file_path = base_dir / f"mHealth_subject{sid}.log"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing mHealth subject file: {file_path}")

        df = pd.read_csv(file_path, sep=r"\s+", header=None)
        if df.shape[1] != 24:
            raise ValueError(f"{file_path} expected 24 columns, got {df.shape[1]}.")

        signals = df.iloc[:, :23].to_numpy(dtype=np.float32)
        raw_labels = df.iloc[:, 23].to_numpy(dtype=np.int64)
        del df

        total_null_rows += int((raw_labels == 0).sum())
        blocks = extract_pure_contiguous_blocks(
            labels=raw_labels,
            exclude_label=0,
            valid_labels=valid_labels,
        )
        total_blocks += len(blocks)

        for start, end, raw_lbl in blocks:
            blk_wins, blk_dropped = slice_pure_windows_from_block(
                signals[start:end], window_size=window_size, step_size=step_size
            )
            dropped_invalid += blk_dropped
            mapped_lbl = label_to_idx[raw_lbl]
            for win in blk_wins:
                windows_all.append(win)
                labels_all.append(mapped_lbl)
                subjects_all.append(int(sid))

    if not windows_all:
        raise ValueError(f"No valid pure windows extracted for mHealth subjects {subject_ids}.")

    X = np.stack(windows_all, axis=0).astype(np.float32, copy=False)
    y = np.asarray(labels_all, dtype=np.int64)
    subj = np.asarray(subjects_all, dtype=np.int64)
    pure = np.ones(len(y), dtype=bool)

    stats = {
        "blocks": total_blocks,
        "null_rows_excluded": total_null_rows,
        "dropped_invalid_windows": dropped_invalid,
    }
    return SplitData(X=X, y=y, subjects=subj, is_pure_window=pure), stats


def load_mhealth(
    data_dir: Path = MHEALTH_DIR,
    window_size: int = MHEALTH_WINDOW_SIZE,
    step_size: int = MHEALTH_STEP_SIZE,
    scaler_type: str = "standard",
    train_subjects: Sequence[int] = MHEALTH_TRAIN_SUBJECTS,
    val_subjects: Sequence[int] = MHEALTH_VAL_SUBJECTS,
    test_subjects: Sequence[int] = MHEALTH_TEST_SUBJECTS,
) -> DatasetBundle:
    """Load mHealth with subject-disjoint splits, pure block windowing, and train-only scaling."""
    validate_disjoint_subjects(train_subjects, val_subjects, test_subjects)
    base_dir = Path(data_dir)
    label_to_idx = {raw_id: idx for idx, raw_id in enumerate(MHEALTH_RAW_CLASS_IDS)}

    train_split, tr_stats = _build_mhealth_split(
        base_dir, train_subjects, window_size, step_size, label_to_idx
    )
    val_split, va_stats = _build_mhealth_split(
        base_dir, val_subjects, window_size, step_size, label_to_idx
    )
    test_split, te_stats = _build_mhealth_split(
        base_dir, test_subjects, window_size, step_size, label_to_idx
    )

    scaler = ChannelScaler(scaler_type=scaler_type).fit(train_split.X)
    train_split.X = scaler.transform(train_split.X, inplace=True)
    val_split.X = scaler.transform(val_split.X, inplace=True)
    test_split.X = scaler.transform(test_split.X, inplace=True)

    return DatasetBundle(
        name="mHealth",
        train=train_split,
        val=val_split,
        test=test_split,
        channel_names=list(MHEALTH_CHANNELS),
        class_names=dict(MHEALTH_CLASS_NAMES),
        raw_class_ids=list(MHEALTH_RAW_CLASS_IDS),
        sampling_hz=MHEALTH_SAMPLING_HZ,
        window_size=window_size,
        step_size=step_size,
        scaler_type=scaler_type,
        scaler=scaler,
        tabular_scaler=None,
        metadata={
            "contiguous_blocks_per_split": {
                "train": tr_stats["blocks"],
                "val": va_stats["blocks"],
                "test": te_stats["blocks"],
            },
            "null_rows_excluded_per_split": {
                "train": tr_stats["null_rows_excluded"],
                "val": va_stats["null_rows_excluded"],
                "test": te_stats["null_rows_excluded"],
            },
            "dropped_nan_windows_per_split": {
                "train": tr_stats["dropped_invalid_windows"],
                "val": va_stats["dropped_invalid_windows"],
                "test": te_stats["dropped_invalid_windows"],
            },
        },
    )
