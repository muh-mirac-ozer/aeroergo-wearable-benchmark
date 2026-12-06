"""Central configuration, verified dataset schemas, and runtime helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

WORKSPACE_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_RAW_DIR: Path = WORKSPACE_ROOT / "data" / "raw"
UCI_HAR_DIR: Path = DATA_RAW_DIR / "uci_har"
MHEALTH_DIR: Path = DATA_RAW_DIR / "mhealth"
PAMAP2_DIR: Path = DATA_RAW_DIR / "pamap2"
MODELS_DIR: Path = WORKSPACE_ROOT / "models"
RESULTS_DIR: Path = WORKSPACE_ROOT / "results"
MPL_CACHE_DIR: Path = WORKSPACE_ROOT / ".cache" / "matplotlib"

RANDOM_SEED: int = 42


def configure_runtime() -> None:
    """Configure deterministic, headless-safe runtime settings for CPU execution."""
    MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# UCI HAR Dataset (50 Hz, waist smartphone IMU, 30 subjects, 6 activities)
# ---------------------------------------------------------------------------
UCI_HAR_SAMPLING_HZ: int = 50
UCI_HAR_WINDOW_SIZE: int = 128
UCI_HAR_STEP_SIZE: int = 64

UCI_HAR_SIGNAL_CHANNELS: List[str] = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

UCI_HAR_RAW_CLASS_IDS: List[int] = [1, 2, 3, 4, 5, 6]
UCI_HAR_CLASS_NAMES: Dict[int, str] = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING",
}

# Official 21 train subjects deterministically partitioned into 17 train / 4 val;
# Official 9 test subjects remain strictly untouched and locked as test.
UCI_HAR_TRAIN_SUBJECTS: List[int] = [
    1, 5, 6, 7, 8, 11, 15, 16, 17, 19, 22, 23, 25, 26, 27, 29, 30
]
UCI_HAR_VAL_SUBJECTS: List[int] = [3, 14, 21, 28]
UCI_HAR_TEST_SUBJECTS: List[int] = [2, 4, 9, 10, 12, 13, 18, 20, 24]


# ---------------------------------------------------------------------------
# mHealth Dataset (50 Hz, 23 channels: chest acc, ECG, left ankle, right arm)
# ---------------------------------------------------------------------------
MHEALTH_SAMPLING_HZ: int = 50
MHEALTH_WINDOW_SIZE: int = 128
MHEALTH_STEP_SIZE: int = 64

MHEALTH_CHANNELS: List[str] = [
    "chest_acc_x",
    "chest_acc_y",
    "chest_acc_z",
    "ecg_lead1",
    "ecg_lead2",
    "left_ankle_acc_x",
    "left_ankle_acc_y",
    "left_ankle_acc_z",
    "left_ankle_gyro_x",
    "left_ankle_gyro_y",
    "left_ankle_gyro_z",
    "left_ankle_mag_x",
    "left_ankle_mag_y",
    "left_ankle_mag_z",
    "right_arm_acc_x",
    "right_arm_acc_y",
    "right_arm_acc_z",
    "right_arm_gyro_x",
    "right_arm_gyro_y",
    "right_arm_gyro_z",
    "right_arm_mag_x",
    "right_arm_mag_y",
    "right_arm_mag_z",
]

MHEALTH_RAW_CLASS_IDS: List[int] = list(range(1, 13))
MHEALTH_CLASS_NAMES: Dict[int, str] = {
    0: "Standing still",
    1: "Sitting and relaxing",
    2: "Lying down",
    3: "Walking",
    4: "Climbing stairs",
    5: "Waist bends forward",
    6: "Frontal elevation of arms",
    7: "Knees bending (crouching)",
    8: "Cycling",
    9: "Jogging",
    10: "Running",
    11: "Jump front & back",
}

MHEALTH_TRAIN_SUBJECTS: List[int] = [1, 2, 3, 4, 5, 6]
MHEALTH_VAL_SUBJECTS: List[int] = [7, 8]
MHEALTH_TEST_SUBJECTS: List[int] = [9, 10]


# ---------------------------------------------------------------------------
# PAMAP2 Protocol Dataset (100 Hz, 27 IMU channels + optional ~9 Hz HR)
# ---------------------------------------------------------------------------
PAMAP2_SAMPLING_HZ: int = 100
PAMAP2_WINDOW_SIZE: int = 200
PAMAP2_STEP_SIZE: int = 100

PAMAP2_EXCLUDED_SUBSETS: List[str] = ["Optional"]
PAMAP2_EXCLUDED_SUBJECTS: List[int] = [109]

PAMAP2_TIMESTAMP_COL: int = 0
PAMAP2_ACTIVITY_COL: int = 1
PAMAP2_HR_COL: int = 2

# 0-based column indices for acc16g (xyz), gyro (xyz), mag (xyz) across hand, chest, ankle
PAMAP2_IMU_COL_INDICES: List[int] = [
    4, 5, 6, 10, 11, 12, 13, 14, 15,      # hand IMU (cols 4-20, 0-based 3-19)
    21, 22, 23, 27, 28, 29, 30, 31, 32,   # chest IMU (cols 21-37, 0-based 20-36)
    38, 39, 40, 44, 45, 46, 47, 48, 49,   # ankle IMU (cols 38-54, 0-based 37-53)
]

PAMAP2_IMU_CHANNELS: List[str] = [
    "hand_acc16g_x", "hand_acc16g_y", "hand_acc16g_z",
    "hand_gyro_x", "hand_gyro_y", "hand_gyro_z",
    "hand_mag_x", "hand_mag_y", "hand_mag_z",
    "chest_acc16g_x", "chest_acc16g_y", "chest_acc16g_z",
    "chest_gyro_x", "chest_gyro_y", "chest_gyro_z",
    "chest_mag_x", "chest_mag_y", "chest_mag_z",
    "ankle_acc16g_x", "ankle_acc16g_y", "ankle_acc16g_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
]

PAMAP2_RAW_CLASS_IDS: List[int] = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
PAMAP2_CLASS_NAMES: Dict[int, str] = {
    0: "lying",
    1: "sitting",
    2: "standing",
    3: "walking",
    4: "running",
    5: "cycling",
    6: "Nordic walking",
    7: "ascending stairs",
    8: "descending stairs",
    9: "vacuum cleaning",
    10: "ironing",
    11: "rope jumping",
}

PAMAP2_TRAIN_SUBJECTS: List[int] = [101, 103, 104, 107, 108]
PAMAP2_VAL_SUBJECTS: List[int] = [102]
PAMAP2_TEST_SUBJECTS: List[int] = [105, 106]

PAMAP2_MAX_IMU_INTERP_GAP: int = 60
PAMAP2_MAX_DT_SEC: float = 0.05
