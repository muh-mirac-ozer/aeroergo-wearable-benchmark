"""Fast vectorized time, energy, and spectral feature extraction for sensor windows."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

FEATURE_STAT_NAMES: List[str] = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "iqr",
    "rms",
    "zcr",
    "skew",
    "kurt",
    "spec_energy",
    "spec_centroid",
    "spec_entropy",
    "diff_rms",
]


def get_extracted_feature_names(channel_names: Sequence[str]) -> List[str]:
    """Return 1-to-1 aligned feature names matching extract_window_features() column order."""
    return [f"{ch}_{stat}" for stat in FEATURE_STAT_NAMES for ch in channel_names]


def extract_window_features(X: np.ndarray) -> np.ndarray:
    """Extract 14 vectorized time/energy/spectral features per channel from (N, T, C) or (T, C).

    Operates in float32 and supports both batch training matrices and single-window (1, T, C)
    real-time inference without scipy overhead.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D (T, C) or 3D (N, T, C) array, got shape {arr.shape}.")

    mean = arr.mean(axis=1)
    std = arr.std(axis=1)
    xmin = arr.min(axis=1)
    xmax = arr.max(axis=1)

    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0], axis=1)
    q25 = q25.astype(np.float32, copy=False)
    med = med.astype(np.float32, copy=False)
    q75 = q75.astype(np.float32, copy=False)
    iqr = q75 - q25

    rms = np.sqrt(np.mean(arr * arr, axis=1))

    centered = arr - mean[:, None, :]
    zcr = np.mean((centered[:, :-1, :] * centered[:, 1:, :]) < 0.0, axis=1, dtype=np.float32)

    safe_std = np.where(std < 1e-6, np.float32(1.0), std)
    z = centered / safe_std[:, None, :]
    z2 = z * z
    skew = np.mean(z2 * z, axis=1)
    kurt = np.mean(z2 * z2, axis=1) - np.float32(3.0)

    spec = np.abs(np.fft.rfft(centered, axis=1))[:, 1:, :].astype(np.float32, copy=False)
    power = spec * spec
    spec_energy = np.mean(power, axis=1)
    power_sum = np.sum(power, axis=1) + np.float32(1e-8)
    freqs = np.arange(1, spec.shape[1] + 1, dtype=np.float32)[None, :, None]
    spec_centroid = np.sum(power * freqs, axis=1) / power_sum
    p_norm = power / power_sum[:, None, :]
    spec_entropy = -np.sum(p_norm * np.log(p_norm + np.float32(1e-8)), axis=1)

    diff_arr = np.diff(arr, axis=1)
    diff_rms = np.sqrt(np.mean(diff_arr * diff_arr, axis=1))

    feats = np.concatenate(
        [
            mean,
            std,
            xmin,
            xmax,
            med,
            iqr,
            rms,
            zcr,
            skew,
            kurt,
            spec_energy,
            spec_centroid,
            spec_entropy,
            diff_rms,
        ],
        axis=1,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
