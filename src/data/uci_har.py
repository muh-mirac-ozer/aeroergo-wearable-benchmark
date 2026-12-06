"""Leak-free UCI HAR dataset loader (128x9 raw Inertial Signals + optional 561 tabular features)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from src.config import (
    UCI_HAR_CLASS_NAMES,
    UCI_HAR_DIR,
    UCI_HAR_RAW_CLASS_IDS,
    UCI_HAR_SAMPLING_HZ,
    UCI_HAR_SIGNAL_CHANNELS,
    UCI_HAR_STEP_SIZE,
    UCI_HAR_TEST_SUBJECTS,
    UCI_HAR_TRAIN_SUBJECTS,
    UCI_HAR_VAL_SUBJECTS,
    UCI_HAR_WINDOW_SIZE,
)
from src.data.base import (
    ChannelScaler,
    DatasetBundle,
    SplitData,
    validate_disjoint_subjects,
)


def _load_inertial_signals(split_dir: Path, split_name: str) -> np.ndarray:
    """Load 9 triaxial signal files into a float32 tensor of shape (N, 128, 9)."""
    signals_dir = split_dir / "Inertial Signals"
    channels = []
    for ch in UCI_HAR_SIGNAL_CHANNELS:
        file_path = signals_dir / f"{ch}_{split_name}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing UCI HAR signal file: {file_path}")
        arr = np.loadtxt(file_path, dtype=np.float32)
        channels.append(arr)
    return np.stack(channels, axis=-1).astype(np.float32, copy=False)


def _load_raw_split(
    base_dir: Path,
    split_name: str,
    include_tabular: bool,
    label_to_idx: Dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    split_dir = base_dir / split_name
    X_sig = _load_inertial_signals(split_dir, split_name)
    y_raw = np.loadtxt(split_dir / f"y_{split_name}.txt", dtype=np.int64)
    subjects = np.loadtxt(split_dir / f"subject_{split_name}.txt", dtype=np.int64)
    y_idx = np.array([label_to_idx[int(lbl)] for lbl in y_raw], dtype=np.int64)

    X_tab = None
    if include_tabular:
        X_tab = np.loadtxt(split_dir / f"X_{split_name}.txt", dtype=np.float32)
    return X_sig, y_idx, subjects, X_tab


def load_uci_har(
    data_dir: Path = UCI_HAR_DIR,
    scaler_type: str = "standard",
    include_tabular: bool = True,
    train_subjects: Sequence[int] = UCI_HAR_TRAIN_SUBJECTS,
    val_subjects: Sequence[int] = UCI_HAR_VAL_SUBJECTS,
    test_subjects: Sequence[int] = UCI_HAR_TEST_SUBJECTS,
) -> DatasetBundle:
    """Load UCI HAR with official 9-subject test split locked and train-only scaling."""
    validate_disjoint_subjects(train_subjects, val_subjects, test_subjects)
    base_dir = Path(data_dir)
    label_to_idx = {raw_id: idx for idx, raw_id in enumerate(UCI_HAR_RAW_CLASS_IDS)}

    X_tr_all, y_tr_all, subj_tr_all, tab_tr_all = _load_raw_split(
        base_dir, "train", include_tabular, label_to_idx
    )
    X_te, y_te, subj_te, tab_te = _load_raw_split(
        base_dir, "test", include_tabular, label_to_idx
    )

    official_train_set = set(np.unique(subj_tr_all).tolist())
    requested_tr_val_set = set(train_subjects) | set(val_subjects)
    if official_train_set != requested_tr_val_set:
        raise ValueError(
            f"Train+Val subjects {sorted(requested_tr_val_set)} do not match "
            f"official UCI HAR train subjects {sorted(official_train_set)}."
        )

    official_test_set = set(np.unique(subj_te).tolist())
    if official_test_set != set(test_subjects):
        raise ValueError(
            f"Test subjects {sorted(test_subjects)} do not match "
            f"official UCI HAR test subjects {sorted(official_test_set)}."
        )

    train_mask = np.isin(subj_tr_all, list(train_subjects))
    val_mask = np.isin(subj_tr_all, list(val_subjects))

    X_tr = np.ascontiguousarray(X_tr_all[train_mask], dtype=np.float32)
    y_tr = y_tr_all[train_mask]
    s_tr = subj_tr_all[train_mask]

    X_va = np.ascontiguousarray(X_tr_all[val_mask], dtype=np.float32)
    y_va = y_tr_all[val_mask]
    s_va = subj_tr_all[val_mask]

    tab_tr = np.ascontiguousarray(tab_tr_all[train_mask], dtype=np.float32) if include_tabular else None
    tab_va = np.ascontiguousarray(tab_tr_all[val_mask], dtype=np.float32) if include_tabular else None

    del X_tr_all, tab_tr_all

    scaler = ChannelScaler(scaler_type=scaler_type).fit(X_tr)
    X_tr = scaler.transform(X_tr, inplace=True)
    X_va = scaler.transform(X_va, inplace=True)
    X_te = scaler.transform(X_te, inplace=True)

    tabular_scaler = None
    if include_tabular:
        tabular_scaler = ChannelScaler(scaler_type=scaler_type).fit(tab_tr)
        tab_tr = tabular_scaler.transform(tab_tr, inplace=True)
        tab_va = tabular_scaler.transform(tab_va, inplace=True)
        tab_te = tabular_scaler.transform(tab_te, inplace=True)

    train_split = SplitData(
        X=X_tr,
        y=y_tr,
        subjects=s_tr,
        is_pure_window=np.ones(len(y_tr), dtype=bool),
        X_tabular=tab_tr,
    )
    val_split = SplitData(
        X=X_va,
        y=y_va,
        subjects=s_va,
        is_pure_window=np.ones(len(y_va), dtype=bool),
        X_tabular=tab_va,
    )
    test_split = SplitData(
        X=X_te,
        y=y_te,
        subjects=subj_te,
        is_pure_window=np.ones(len(y_te), dtype=bool),
        X_tabular=tab_te,
    )

    return DatasetBundle(
        name="UCI_HAR",
        train=train_split,
        val=val_split,
        test=test_split,
        channel_names=list(UCI_HAR_SIGNAL_CHANNELS),
        class_names=dict(UCI_HAR_CLASS_NAMES),
        raw_class_ids=list(UCI_HAR_RAW_CLASS_IDS),
        sampling_hz=UCI_HAR_SAMPLING_HZ,
        window_size=UCI_HAR_WINDOW_SIZE,
        step_size=UCI_HAR_STEP_SIZE,
        scaler_type=scaler_type,
        scaler=scaler,
        tabular_scaler=tabular_scaler,
        metadata={
            "official_test_locked": True,
            "include_tabular": include_tabular,
            "tabular_dim": int(tab_tr.shape[1]) if tab_tr is not None else 0,
            "dropped_nan_windows_per_split": {"train": 0, "val": 0, "test": 0},
        },
    )
