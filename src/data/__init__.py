"""Unified leak-free data loaders and class weighting utilities."""

from src.data.base import ChannelScaler, DatasetBundle, SplitData
from src.data.mhealth import load_mhealth
from src.data.pamap2 import load_pamap2
from src.data.uci_har import load_uci_har
from src.data.weights import (
    WEIGHT_STRATEGIES,
    compute_class_weights,
    to_sklearn_class_weight,
    to_torch_weights,
)

__all__ = [
    "ChannelScaler",
    "DatasetBundle",
    "SplitData",
    "WEIGHT_STRATEGIES",
    "compute_class_weights",
    "load_mhealth",
    "load_pamap2",
    "load_uci_har",
    "to_sklearn_class_weight",
    "to_torch_weights",
]
