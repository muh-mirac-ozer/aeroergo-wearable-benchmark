"""Unified V2 dataset loaders (LARa v3, Skoda, UCI OPPORTUNITY, plus V1 UCI HAR, mHealth, PAMAP2, UCI HAPT)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    MHEALTH_CHANNELS,
    MHEALTH_CLASS_NAMES,
    MHEALTH_TRAIN_SUBJECTS,
    MHEALTH_VAL_SUBJECTS,
    MHEALTH_TEST_SUBJECTS,
    PAMAP2_CLASS_NAMES,
    PAMAP2_IMU_CHANNELS,
    UCI_HAR_CLASS_NAMES,
    UCI_HAR_TRAIN_SUBJECTS,
    UCI_HAR_VAL_SUBJECTS,
    UCI_HAR_TEST_SUBJECTS,
)
from src.data.base import (
    ChannelScaler,
    DatasetBundle,
    SplitData,
    extract_pure_contiguous_blocks,
    slice_pure_windows_from_block,
    validate_disjoint_subjects,
)
from src.data.mhealth import load_mhealth
from src.data.pamap2 import load_pamap2
from src.data.uci_har import load_uci_har
from src.run_phase6d_stream_and_external import (
    UCI_HAPT_CHANNELS,
    UCI_HAPT_CLASS_NAMES,
    _load_uci_hapt_bundle,
)
from src.xai.ergonomics import RISK_MAP

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_V2 = WORKSPACE_ROOT / "data" / "raw_v2"
LARA_MOTIONMINERS_DIR = DATA_RAW_V2 / "lara" / "IMU data (annotated) _ MotionMiners Sensors"
SKODA_DIR = DATA_RAW_V2 / "skoda"
OPP_DATA_DIR = DATA_RAW_V2 / "opportunity" / "OpportunityUCIDataset" / "dataset"

V2_ALL_KEYS: List[str] = [
    "uci_har",
    "mhealth",
    "pamap2",
    "uci_hapt",
    "lara",
    "skoda",
    "opportunity",
]

# ---------------------------------------------------------------------------
# Schemas, Modality Triads & Domain-Grounded REBA Risk Mappings
# ---------------------------------------------------------------------------
LARA_CHANNELS: List[str] = [
    "AccX_L", "AccY_L", "AccZ_L", "GyrX_L", "GyrY_L", "GyrZ_L", "MagX_L", "MagY_L", "MagZ_L",
    "AccX_T", "AccY_T", "AccZ_T", "GyrX_T", "GyrY_T", "GyrZ_T", "MagX_T", "MagY_T", "MagZ_T",
    "AccX_R", "AccY_R", "AccZ_R", "GyrX_R", "GyrY_R", "GyrZ_R", "MagX_R", "MagY_R", "MagZ_R",
]
LARA_CLASS_NAMES: Dict[int, str] = {
    0: "Standing",
    1: "Walking",
    2: "Carting",
    3: "Handling upwards",
    4: "Handling centered",
    5: "Handling downwards",
}
LARA_REBA_MAP: Dict[int, Tuple[int, int]] = {
    0: (0, 2),  # Standing -> Low
    1: (0, 2),  # Walking -> Low
    2: (1, 5),  # Carting (push/pull cart) -> Moderate
    3: (2, 8),  # Handling upwards (overhead reach) -> High
    4: (1, 5),  # Handling centered (waist height) -> Moderate
    5: (2, 9),  # Handling downwards (stooped trunk flexion/lift) -> High
}

SKODA_CHANNELS: List[str] = [
    f"node{s:02d}_acc_{ax}" for s in range(20) for ax in ("x", "y", "z")
]
SKODA_CLASS_NAMES: Dict[int, str] = {
    0: "Write on notepad",
    1: "Open hood",
    2: "Close hood",
    3: "Check gaps front door",
    4: "Open left front door",
    5: "Close left front door",
    6: "Close both left doors",
    7: "Check trunk gaps",
    8: "Open and close trunk",
    9: "Check steering wheel",
}
SKODA_REBA_MAP: Dict[int, Tuple[int, int]] = {
    0: (0, 2),  # Write on notepad -> Low
    1: (2, 8),  # Open hood (overhead reach/trunk lean) -> High
    2: (2, 8),  # Close hood (overhead pull-down) -> High
    3: (1, 5),  # Check gaps front door -> Moderate
    4: (1, 5),  # Open left front door -> Moderate
    5: (1, 5),  # Close left front door -> Moderate
    6: (1, 6),  # Close both left doors -> Moderate
    7: (2, 8),  # Check trunk gaps (stooped torso inspection) -> High
    8: (2, 8),  # Open and close trunk (flexion + overhead reach) -> High
    9: (0, 3),  # Check steering wheel -> Low
}

OPP_IMU_NAMES = ["BACK", "RUA", "RLA", "LUA", "LLA"]
OPP_CHANNELS: List[str] = [
    f"{node}_{sig}"
    for node in OPP_IMU_NAMES
    for sig in ("accX", "accY", "accZ", "gyroX", "gyroY", "gyroZ", "magX", "magY", "magZ")
]
# 0-based column indices in Opportunity *.dat (cols 38-46, 51-59, 64-72, 77-85, 90-98 1-based)
OPP_IMU_COL_INDICES: List[int] = (
    list(range(37, 46))
    + list(range(50, 59))
    + list(range(63, 72))
    + list(range(76, 85))
    + list(range(89, 98))
)
OPP_ML_RAW_IDS: List[int] = [
    404505, 404508, 404511, 404516, 404517, 404519, 404520, 405506,
    406505, 406508, 406511, 406516, 406517, 406519, 406520, 407521, 408512,
]
OPP_CLASS_NAMES: Dict[int, str] = {
    0: "Unlock",
    1: "Stir",
    2: "Lock",
    3: "Close",
    4: "Reach",
    5: "Open",
    6: "Sip",
    7: "Clean",
    8: "Bite",
    9: "Cut",
    10: "Spread",
    11: "Release",
    12: "Move",
    13: "Door 1",
    14: "Door 2",
    15: "Drawer 1",
    16: "Toggle Switch",
}
# Correct 17 ML_Both_Arms combined labels from Opportunity label_legend.txt (action + object):
OPP_CLASS_NAMES = {
    0: "Close Door 2 (R)",
    1: "Close Drawer 3 (R)",
    2: "Close Drawer 2 (R)",
    3: "Close Door 1 (R)",
    4: "Close Door 2",
    5: "Close Drawer 1 (R)",
    6: "Close Fridge (R)",
    7: "Close Dishwasher (R)",
    8: "Open Door 2 (R)",
    9: "Open Drawer 3 (R)",
    10: "Open Drawer 2 (R)",
    11: "Open Door 1 (R)",
    12: "Open Door 2",
    13: "Open Drawer 1 (R)",
    14: "Open Fridge (R)",
    15: "Drink from Cup",
    16: "Clean Table",
}
OPP_REBA_MAP: Dict[int, Tuple[int, int]] = {
    0: (1, 5), 1: (2, 8), 2: (1, 5), 3: (1, 5), 4: (1, 5), 5: (1, 4),
    6: (1, 5), 7: (2, 8), 8: (1, 5), 9: (2, 8), 10: (1, 5), 11: (1, 5),
    12: (1, 5), 13: (1, 4), 14: (1, 5), 15: (0, 2), 16: (1, 6),
}

UCI_HAPT_REBA_MAP: Dict[int, Tuple[int, int]] = {
    0: (0, 2), 1: (1, 5), 2: (1, 5), 3: (1, 4), 4: (1, 5), 5: (2, 9),
    6: (1, 6), 7: (1, 6), 8: (2, 8), 9: (2, 8), 10: (2, 9), 11: (2, 9),
}


def _modality_meta(dataset_key: str) -> Dict[str, Any]:
    if dataset_key == "uci_har":
        return {
            "display_name": "UCI HAR",
            "domain": "Smartphone Waist",
            "acc_unit": "g",
            "acc_triads": [(0, 1, 2), (6, 7, 8)],
            "gyro_triads": [(3, 4, 5)],
            "mag_indices": [],
            "imu_groups": {"Body Acc": [0, 1, 2], "Body Gyro": [3, 4, 5], "Total Acc": [6, 7, 8]},
            "reba_map": RISK_MAP["uci_har"],
        }
    if dataset_key == "uci_hapt":
        return {
            "display_name": "UCI HAPT",
            "domain": "Smartphone Transitions",
            "acc_unit": "g",
            "acc_triads": [(0, 1, 2)],
            "gyro_triads": [(3, 4, 5)],
            "mag_indices": [],
            "imu_groups": {"Waist Acc": [0, 1, 2], "Waist Gyro": [3, 4, 5]},
            "reba_map": UCI_HAPT_REBA_MAP,
        }
    if dataset_key == "mhealth":
        return {
            "display_name": "mHealth",
            "domain": "Multi-Body + ECG",
            "acc_unit": "m/s^2",
            "acc_triads": [(0, 1, 2), (5, 6, 7), (14, 15, 16)],
            "gyro_triads": [(8, 9, 10), (17, 18, 19)],
            "mag_indices": [11, 12, 13, 20, 21, 22],
            "imu_groups": {
                "Left Ankle IMU": list(range(5, 14)),
                "Right Arm IMU": list(range(14, 23)),
                "Chest Acc": [0, 1, 2],
            },
            "reba_map": RISK_MAP["mhealth"],
        }
    if dataset_key == "pamap2":
        # With HR at col 0; hand 1..9, chest 10..18, ankle 19..27
        return {
            "display_name": "PAMAP2",
            "domain": "Multi-IMU + HR",
            "acc_unit": "m/s^2",
            "acc_triads": [(1, 2, 3), (10, 11, 12), (19, 20, 21)],
            "gyro_triads": [(4, 5, 6), (13, 14, 15), (22, 23, 24)],
            "mag_indices": [7, 8, 9, 16, 17, 18, 25, 26, 27],
            "imu_groups": {
                "Hand IMU": list(range(1, 10)),
                "Chest IMU": list(range(10, 19)),
                "Ankle IMU": list(range(19, 28)),
            },
            "reba_map": RISK_MAP["pamap2"],
        }
    if dataset_key == "lara":
        return {
            "display_name": "LARa",
            "domain": "Industrial Logistics (TU Dortmund)",
            "acc_unit": "m/s^2",
            "acc_triads": [(0, 1, 2), (9, 10, 11), (18, 19, 20)],
            "gyro_triads": [(3, 4, 5), (12, 13, 14), (21, 22, 23)],
            "mag_indices": [6, 7, 8, 15, 16, 17, 24, 25, 26],
            "imu_groups": {
                "Left Wrist IMU": list(range(0, 9)),
                "Torso IMU": list(range(9, 18)),
                "Right Wrist IMU": list(range(18, 27)),
            },
            "reba_map": LARA_REBA_MAP,
        }
    if dataset_key == "skoda":
        return {
            "display_name": "Skoda",
            "domain": "Automotive Assembly Line",
            "acc_unit": "scaled g",
            "acc_triads": [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(20)],
            "gyro_triads": [],
            "mag_indices": [],
            "imu_groups": {
                "Arm Node Group 0 (Nodes 0-4)": list(range(0, 15)),
                "Arm Node Group 1 (Nodes 5-9)": list(range(15, 30)),
            },
            "reba_map": SKODA_REBA_MAP,
        }
    if dataset_key == "opportunity":
        return {
            "display_name": "Opportunity",
            "domain": "Multi-IMU Manipulation + Null",
            "acc_unit": "m/s^2",
            "acc_triads": [(9 * i, 9 * i + 1, 9 * i + 2) for i in range(5)],
            "gyro_triads": [(9 * i + 3, 9 * i + 4, 9 * i + 5) for i in range(5)],
            "mag_indices": [9 * i + ax for i in range(5) for ax in (6, 7, 8)],
            "imu_groups": {
                f"{node} IMU": list(range(9 * i, 9 * (i + 1)))
                for i, node in enumerate(OPP_IMU_NAMES)
            },
            "reba_map": OPP_REBA_MAP,
        }
    raise ValueError(f"Unknown dataset key: {dataset_key}")


# ---------------------------------------------------------------------------
# Industrial Dataset Loaders (Zero Leakage, Pure Contiguous Windows)
# ---------------------------------------------------------------------------
def load_lara(
    scaler_type: str = "standard",
    window_size: int = 200,
    step_size: int = 200,
    train_subjects: Sequence[int] = (7, 8, 9, 10, 11),
    val_subjects: Sequence[int] = (12,),
    test_subjects: Sequence[int] = (13, 14),
) -> DatasetBundle:
    """Load LARa v3 MotionMiners warehouse logistics IMU dataset (27ch @ 100Hz, 6 ergonomic classes)."""
    validate_disjoint_subjects(train_subjects, val_subjects, test_subjects)
    assert LARA_MOTIONMINERS_DIR.is_dir(), f"Missing LARa dir: {LARA_MOTIONMINERS_DIR}"

    acc_cols = [0, 1, 2, 9, 10, 11, 18, 19, 20]
    acc_scale_si = np.float32(9.81 / 4096.0)  # MotionMiners 4096 LSB = 1g -> SI m/s^2
    valid_labels = set(range(6))

    def _load_subs(sub_ids: Sequence[int]) -> SplitData:
        wins_all, y_all, s_all = [], [], []
        for sid in sub_ids:
            sdir = LARA_MOTIONMINERS_DIR / f"S{sid:02d}"
            csvs = sorted([f for f in sdir.glob("*.csv") if not f.name.endswith("_labels.csv")])
            for cf in csvs:
                df = pd.read_csv(cf)
                sig = df[LARA_CHANNELS].to_numpy(dtype=np.float32)
                sig[:, acc_cols] *= acc_scale_si
                labels = df["Class"].to_numpy(dtype=np.int64)
                ts_sec = df["Time"].to_numpy(dtype=np.float64) * 1e-3
                blocks = extract_pure_contiguous_blocks(
                    labels=labels,
                    exclude_label=-1,
                    valid_labels=valid_labels,
                    timestamps=ts_sec,
                    max_dt=0.05,
                )
                for bs, be, lbl in blocks:
                    w_list, _ = slice_pure_windows_from_block(sig[bs:be], window_size=window_size, step_size=step_size)
                    for w in w_list:
                        wins_all.append(w)
                        y_all.append(lbl)
                        s_all.append(int(sid))
                del df
        return SplitData(
            X=np.stack(wins_all, axis=0).astype(np.float32, copy=False),
            y=np.asarray(y_all, dtype=np.int64),
            subjects=np.asarray(s_all, dtype=np.int64),
            is_pure_window=np.ones(len(y_all), dtype=bool),
        )

    tr_sp = _load_subs(train_subjects)
    va_sp = _load_subs(val_subjects)
    te_sp = _load_subs(test_subjects)

    scaler = ChannelScaler(scaler_type=scaler_type).fit(tr_sp.X)
    tr_sp.X = scaler.transform(tr_sp.X, inplace=True)
    va_sp.X = scaler.transform(va_sp.X, inplace=True)
    te_sp.X = scaler.transform(te_sp.X, inplace=True)

    return DatasetBundle(
        name="LARa",
        train=tr_sp,
        val=va_sp,
        test=te_sp,
        channel_names=list(LARA_CHANNELS),
        class_names=dict(LARA_CLASS_NAMES),
        raw_class_ids=list(range(6)),
        sampling_hz=100,
        window_size=window_size,
        step_size=step_size,
        scaler_type=scaler_type,
        scaler=scaler,
        metadata=_modality_meta("lara"),
    )


def load_skoda(
    scaler_type: str = "standard",
    fold: Optional[int] = None,
) -> DatasetBundle:
    """Load Skoda Mini Checkpoint (60ch @ 98Hz, 10 assembly tasks) with strictly episode-disjoint chronological splits.

    Each gesture class occurs across ~70-77 contiguous repetition episodes separated by Null class segments.
    Splitting strictly by chronological episode ID prevents adjacent-window temporal leakage present in
    shuffled cross-validation indices.
    """
    X_raw = np.transpose(np.load(SKODA_DIR / "Skoda_X.npy"), (0, 2, 1)).astype(np.float32)  # (N, 100, 60)
    y_raw = np.load(SKODA_DIR / "Skoda_y.npy").astype(np.int64)

    breaks = np.where(y_raw[1:] != y_raw[:-1])[0] + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(y_raw)]

    # Assign unique chronological episode ID to each contiguous active gesture run (excluding class 0 Null)
    tr_idx, va_idx, te_idx = [], [], []
    tr_ep, va_ep, te_ep = [], [], []

    ep_global = 0
    for cid in range(1, 11):
        cls_eps = [(int(s), int(e)) for s, e in zip(starts, ends) if int(y_raw[s]) == cid]
        n_ep = len(cls_eps)
        # Assign 5 chronological episode quintiles per class
        q_edges = [int(round(k * n_ep / 5.0)) for k in range(6)]
        test_q = 4 if fold is None else int(fold % 5)
        val_q = (test_q - 1) % 5

        for qi in range(5):
            ep_slice = cls_eps[q_edges[qi] : q_edges[qi + 1]]
            for s, e in ep_slice:
                ep_global += 1
                # Drop boundary windows on val/test episodes if >=3 windows for extra temporal guard
                inds = list(range(s + 1, e - 1)) if (qi in (test_q, val_q) and (e - s) >= 4) else list(range(s, e))
                if qi == test_q:
                    te_idx.extend(inds)
                    te_ep.extend([ep_global] * len(inds))
                elif qi == val_q:
                    va_idx.extend(inds)
                    va_ep.extend([ep_global] * len(inds))
                else:
                    tr_idx.extend(inds)
                    tr_ep.extend([ep_global] * len(inds))

    def _mk(indices: List[int], eps: List[int]) -> SplitData:
        idx_arr = np.asarray(indices, dtype=np.int64)
        return SplitData(
            X=np.ascontiguousarray(X_raw[idx_arr], dtype=np.float32),
            y=(y_raw[idx_arr] - 1).astype(np.int64),  # 1..10 -> 0..9
            subjects=np.asarray(eps, dtype=np.int64),
            is_pure_window=np.ones(len(idx_arr), dtype=bool),
        )

    tr_sp = _mk(tr_idx, tr_ep)
    va_sp = _mk(va_idx, va_ep)
    te_sp = _mk(te_idx, te_ep)

    scaler = ChannelScaler(scaler_type=scaler_type).fit(tr_sp.X)
    tr_sp.X = scaler.transform(tr_sp.X, inplace=True)
    va_sp.X = scaler.transform(va_sp.X, inplace=True)
    te_sp.X = scaler.transform(te_sp.X, inplace=True)

    return DatasetBundle(
        name="Skoda",
        train=tr_sp,
        val=va_sp,
        test=te_sp,
        channel_names=list(SKODA_CHANNELS),
        class_names=dict(SKODA_CLASS_NAMES),
        raw_class_ids=list(range(1, 11)),
        sampling_hz=98,
        window_size=100,
        step_size=50,
        scaler_type=scaler_type,
        scaler=scaler,
        metadata=_modality_meta("skoda"),
    )


def load_opportunity(
    scaler_type: str = "standard",
    window_size: int = 30,
    step_size: int = 15,
    train_subjects: Sequence[int] = (1, 2),
    val_subjects: Sequence[int] = (3,),
    test_subjects: Sequence[int] = (4,),
) -> DatasetBundle:
    """Load raw UCI OPPORTUNITY (45ch 5-IMU Acc/Gyro/Mag @ 30Hz, 17 ML_Both_Arms manipulation classes)."""
    validate_disjoint_subjects(train_subjects, val_subjects, test_subjects)
    assert OPP_DATA_DIR.is_dir(), f"Missing Opportunity dir: {OPP_DATA_DIR}"

    label_to_idx = {rid: idx for idx, rid in enumerate(OPP_ML_RAW_IDS)}
    valid_labels = set(label_to_idx.keys())
    acc_local_cols = [9 * i + ax for i in range(5) for ax in (0, 1, 2)]
    acc_scale_si = np.float32(9.81 / 1000.0)  # milli-g -> m/s^2
    usecols = list(OPP_IMU_COL_INDICES) + [249]  # 0-based col 249 = ML_Both_Arms

    def _load_subs(sub_ids: Sequence[int]) -> SplitData:
        wins_all, y_all, s_all = [], [], []
        for sid in sub_ids:
            files = sorted(OPP_DATA_DIR.glob(f"S{sid}-*.dat"))
            for fp in files:
                arr = np.loadtxt(fp, dtype=np.float32, usecols=usecols)
                sig = arr[:, :-1]
                sig[:, acc_local_cols] *= acc_scale_si
                labels = arr[:, -1].astype(np.int64)
                blocks = extract_pure_contiguous_blocks(labels=labels, exclude_label=0, valid_labels=valid_labels)
                for bs, be, raw_lbl in blocks:
                    blk = sig[bs:be]
                    # Causal limited linear interpolation only inside pure contiguous blocks (gap <= 10)
                    if not np.isfinite(blk).all():
                        blk_df = pd.DataFrame(blk).interpolate(method="linear", limit=10, limit_direction="forward")
                        blk = blk_df.to_numpy(dtype=np.float32)
                    w_list, _ = slice_pure_windows_from_block(blk, window_size=window_size, step_size=step_size)
                    cls_idx = label_to_idx[raw_lbl]
                    for w in w_list:
                        wins_all.append(w)
                        y_all.append(cls_idx)
                        s_all.append(int(sid))
                del arr
        return SplitData(
            X=np.stack(wins_all, axis=0).astype(np.float32, copy=False),
            y=np.asarray(y_all, dtype=np.int64),
            subjects=np.asarray(s_all, dtype=np.int64),
            is_pure_window=np.ones(len(y_all), dtype=bool),
        )

    tr_sp = _load_subs(train_subjects)
    va_sp = _load_subs(val_subjects)
    te_sp = _load_subs(test_subjects)

    scaler = ChannelScaler(scaler_type=scaler_type).fit(tr_sp.X)
    tr_sp.X = scaler.transform(tr_sp.X, inplace=True)
    va_sp.X = scaler.transform(va_sp.X, inplace=True)
    te_sp.X = scaler.transform(te_sp.X, inplace=True)

    return DatasetBundle(
        name="Opportunity",
        train=tr_sp,
        val=va_sp,
        test=te_sp,
        channel_names=list(OPP_CHANNELS),
        class_names=dict(OPP_CLASS_NAMES),
        raw_class_ids=list(OPP_ML_RAW_IDS),
        sampling_hz=30,
        window_size=window_size,
        step_size=step_size,
        scaler_type=scaler_type,
        scaler=scaler,
        metadata=_modality_meta("opportunity"),
    )


def load_v2_dataset(dataset_key: str, scaler_type: str = "standard") -> DatasetBundle:
    """Unified V2 registry loading any of the 7 benchmark corpora with modality metadata."""
    if dataset_key == "uci_har":
        b = load_uci_har(scaler_type=scaler_type, include_tabular=False)
        b.metadata.update(_modality_meta("uci_har"))
        return b
    if dataset_key == "mhealth":
        b = load_mhealth(scaler_type=scaler_type)
        b.metadata.update(_modality_meta("mhealth"))
        return b
    if dataset_key == "pamap2":
        b = load_pamap2(scaler_type=scaler_type, include_heart_rate=True)
        b.metadata.update(_modality_meta("pamap2"))
        return b
    if dataset_key == "uci_hapt":
        b, _ = _load_uci_hapt_bundle(window_size=64, step_size=32)
        b.metadata.update(_modality_meta("uci_hapt"))
        return b
    if dataset_key == "lara":
        return load_lara(scaler_type=scaler_type)
    if dataset_key == "skoda":
        return load_skoda(scaler_type=scaler_type)
    if dataset_key == "opportunity":
        return load_opportunity(scaler_type=scaler_type)
    raise ValueError(f"Unknown V2 dataset key: '{dataset_key}'")


def get_v2_cv_folds(dataset_key: str, scaler_type: str = "standard") -> Iterator[DatasetBundle]:
    """Lazily yield subject-disjoint (or chronological episode-disjoint for Skoda) CV folds."""
    if dataset_key == "mhealth":
        configs = [
            ([5, 6, 7, 8, 9, 10], [3, 4], [1, 2]),
            ([1, 2, 7, 8, 9, 10], [5, 6], [3, 4]),
            ([1, 2, 3, 4, 9, 10], [7, 8], [5, 6]),
            ([1, 2, 3, 4, 5, 6], [9, 10], [7, 8]),
            ([1, 2, 3, 4, 5, 6], [7, 8], [9, 10]),
        ]
        for tr, va, te in configs:
            b = load_mhealth(scaler_type=scaler_type, train_subjects=tr, val_subjects=va, test_subjects=te)
            b.metadata.update(_modality_meta("mhealth"))
            yield b
        return

    if dataset_key == "pamap2":
        configs = [
            ([104, 105, 106, 107, 108], [102], [101, 103]),
            ([101, 103, 105, 106, 107], [108], [102, 104]),
            ([101, 103, 104, 107, 108], [102], [105, 106]),
            ([101, 102, 103, 104, 105], [106], [107, 108]),
        ]
        for tr, va, te in configs:
            b = load_pamap2(scaler_type=scaler_type, include_heart_rate=True, train_subjects=tr, val_subjects=va, test_subjects=te)
            b.metadata.update(_modality_meta("pamap2"))
            yield b
        return

    if dataset_key == "lara":
        configs = [
            ([9, 10, 11, 12, 13], [14], [7, 8]),
            ([7, 8, 11, 12, 13], [14], [9, 10]),
            ([7, 8, 9, 10, 13], [14], [11, 12]),
            ([7, 8, 9, 10, 11], [12], [13, 14]),
        ]
        for tr, va, te in configs:
            yield load_lara(scaler_type=scaler_type, train_subjects=tr, val_subjects=va, test_subjects=te)
        return

    if dataset_key == "skoda":
        for f in range(5):
            yield load_skoda(scaler_type=scaler_type, fold=f)
        return

    if dataset_key == "opportunity":
        configs = [
            ([2, 3], [4], [1]),
            ([1, 3], [4], [2]),
            ([1, 2], [4], [3]),
            ([1, 2], [3], [4]),
        ]
        for tr, va, te in configs:
            yield load_opportunity(scaler_type=scaler_type, train_subjects=tr, val_subjects=va, test_subjects=te)
        return
