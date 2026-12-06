"""Shared data structures, leak-free channel scaling, and pure block windowing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass
class SplitData:
    """Container for a single subject-disjoint split (train, val, or test)."""

    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    is_pure_window: np.ndarray
    X_tabular: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)
        self.subjects = np.asarray(self.subjects, dtype=np.int64)
        self.is_pure_window = np.asarray(self.is_pure_window, dtype=bool)
        if self.X_tabular is not None:
            self.X_tabular = np.asarray(self.X_tabular, dtype=np.float32)


@dataclass
class DatasetBundle:
    """Unified dataset representation across UCI HAR, mHealth, and PAMAP2."""

    name: str
    train: SplitData
    val: SplitData
    test: SplitData
    channel_names: List[str]
    class_names: Dict[int, str]
    raw_class_ids: List[int]
    sampling_hz: int
    window_size: int
    step_size: int
    scaler_type: str
    scaler: "ChannelScaler"
    tabular_scaler: Optional["ChannelScaler"] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


class ChannelScaler:
    """Train-only channel-wise scaler supporting 'standard', 'robust', and 'none'.

    Operates in float32 to preserve memory on 8 GB RAM hosts.
    """

    VALID_TYPES: Tuple[str, ...] = ("standard", "robust", "none")

    def __init__(self, scaler_type: str = "standard") -> None:
        if scaler_type not in self.VALID_TYPES:
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose from {self.VALID_TYPES}.")
        self.scaler_type = scaler_type
        self.center_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "ChannelScaler":
        if X_train.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got shape {X_train.shape}.")
        n_channels = X_train.shape[-1]
        reduce_axes = tuple(range(X_train.ndim - 1))

        if self.scaler_type == "none":
            self.center_ = np.zeros(n_channels, dtype=np.float32)
            self.scale_ = np.ones(n_channels, dtype=np.float32)
            return self

        if self.scaler_type == "standard":
            center = X_train.mean(axis=reduce_axes, dtype=np.float64).astype(np.float32)
            scale = X_train.std(axis=reduce_axes, dtype=np.float64).astype(np.float32)
        else:  # robust
            center = np.zeros(n_channels, dtype=np.float32)
            scale = np.ones(n_channels, dtype=np.float32)
            for c in range(n_channels):
                q25, q50, q75 = np.percentile(X_train[..., c], [25.0, 50.0, 75.0])
                center[c] = np.float32(q50)
                scale[c] = np.float32(q75 - q25)

        self.center_ = center
        self.scale_ = np.where(scale < 1e-8, np.float32(1.0), scale).astype(np.float32)
        return self

    def transform(self, X: np.ndarray, inplace: bool = False) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("ChannelScaler must be fit on training data before transform().")
        if X.shape[-1] != self.center_.shape[0]:
            raise ValueError(f"Channel mismatch: expected {self.center_.shape[0]}, got {X.shape[-1]}.")

        if inplace:
            out = X if X.dtype == np.float32 else X.astype(np.float32)
            out -= self.center_
            out /= self.scale_
            return out

        out = np.asarray(X, dtype=np.float32) - self.center_
        out /= self.scale_
        return out


def validate_disjoint_subjects(
    train_subjects: Sequence[int],
    val_subjects: Sequence[int],
    test_subjects: Sequence[int],
) -> None:
    """Ensure train, val, and test subject sets are non-empty and strictly disjoint."""
    tr, va, te = set(train_subjects), set(val_subjects), set(test_subjects)
    if not tr or not va or not te:
        raise ValueError(f"Empty split subjects detected: train={tr}, val={va}, test={te}")
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError(
            f"Subject leakage detected! train∩val={tr & va}, train∩test={tr & te}, val∩test={va & te}"
        )


def extract_pure_contiguous_blocks(
    labels: np.ndarray,
    exclude_label: int = 0,
    valid_labels: Optional[Set[int]] = None,
    timestamps: Optional[np.ndarray] = None,
    max_dt: Optional[float] = None,
) -> List[Tuple[int, int, int]]:
    """Return maximal contiguous [start, end) blocks with a single active label and continuous time."""
    n = len(labels)
    if n == 0:
        return []

    label_break = labels[1:] != labels[:-1]
    if timestamps is not None and max_dt is not None:
        dt = np.diff(timestamps)
        time_break = (dt <= 0.0) | (dt > max_dt)
        breaks = np.where(label_break | time_break)[0] + 1
    else:
        breaks = np.where(label_break)[0] + 1

    starts = np.r_[0, breaks]
    ends = np.r_[breaks, n]

    blocks: List[Tuple[int, int, int]] = []
    for s, e in zip(starts, ends):
        lbl = int(labels[s])
        if lbl == exclude_label:
            continue
        if valid_labels is not None and lbl not in valid_labels:
            continue
        blocks.append((int(s), int(e), lbl))
    return blocks


def slice_pure_windows_from_block(
    block_data: np.ndarray,
    window_size: int,
    step_size: int,
) -> Tuple[List[np.ndarray], int]:
    """Slice fixed-length windows strictly inside a pure contiguous activity block.

    Drops any window containing NaN or Inf and returns (windows, dropped_count).
    """
    n_samples = block_data.shape[0]
    if n_samples < window_size:
        return [], 0

    windows: List[np.ndarray] = []
    dropped_invalid = 0
    for start in range(0, n_samples - window_size + 1, step_size):
        win = block_data[start : start + window_size]
        if not np.isfinite(win).all():
            dropped_invalid += 1
            continue
        windows.append(np.ascontiguousarray(win, dtype=np.float32))
    return windows, dropped_invalid
