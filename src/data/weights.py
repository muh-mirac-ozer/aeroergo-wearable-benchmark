"""Single-source class weighting utilities (mean normalized to 1.0).

IMPORTANT: Never combine loss weights with WeightedRandomSampler (no double weighting).
Apply computed weights exclusively via CrossEntropyLoss(weight=...) or sklearn class_weight.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

WEIGHT_STRATEGIES: Tuple[str, ...] = ("none", "inverse", "sqrt_inverse", "effective_number")


def compute_class_weights(
    y_train: np.ndarray,
    num_classes: int,
    strategy: str = "inverse",
    beta: float = 0.999,
    normalize_mean: bool = True,
) -> np.ndarray:
    """Compute per-class loss weights strictly from training labels.

    Args:
        y_train: 1D integer training labels in [0, num_classes - 1].
        num_classes: Total number of active classes K.
        strategy: One of 'none', 'inverse', 'sqrt_inverse', 'effective_number'.
        beta: Decay factor in (0, 1) for Cui et al. effective number weighting.
        normalize_mean: If True, scales weights so mean(weights) == 1.0.
    """
    if strategy not in WEIGHT_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {WEIGHT_STRATEGIES}.")

    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError(f"y_train must be a non-empty 1D array, got shape {y_arr.shape}.")
    if y_arr.min() < 0 or y_arr.max() >= num_classes:
        raise ValueError(f"y_train labels must lie in [0, {num_classes - 1}], got [{y_arr.min()}, {y_arr.max()}].")

    counts = np.bincount(y_arr, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Training split is missing classes: {missing}")

    if strategy == "none":
        weights = np.ones(num_classes, dtype=np.float64)
    elif strategy == "inverse":
        weights = len(y_arr) / (num_classes * counts)
    elif strategy == "sqrt_inverse":
        weights = np.sqrt(len(y_arr) / (num_classes * counts))
    else:  # effective_number (Cui et al., CVPR 2019)
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {beta}.")
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / effective_num

    if normalize_mean:
        weights *= num_classes / np.sum(weights)

    return weights.astype(np.float32)


def to_torch_weights(weights: np.ndarray, device: str = "cpu"):
    """Convert float32 numpy class weights to a torch.Tensor on the target device."""
    import torch

    return torch.tensor(weights, dtype=torch.float32, device=device)


def to_sklearn_class_weight(weights: np.ndarray) -> Dict[int, float]:
    """Convert class weight array into a scikit-learn class_weight dictionary."""
    return {int(i): float(w) for i, w in enumerate(weights)}
