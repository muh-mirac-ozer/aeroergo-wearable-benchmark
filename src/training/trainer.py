"""Leak-free PyTorch training loop selecting checkpoints strictly via val_macro_f1."""

from __future__ import annotations

import copy
import random
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.base import SplitData
from src.data.weights import compute_class_weights, to_torch_weights


def set_seed(seed: int = 42, num_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)


@torch.inference_mode()
def predict_torch(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Run batched inference in eval/inference_mode and return predicted class indices."""
    model.eval()
    preds = []
    n = len(X)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[start : start + batch_size], dtype=np.float32))
        logits = model(xb)
        preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_torch_model(
    model: nn.Module,
    train_split: SplitData,
    val_split: SplitData,
    num_classes: int,
    weight_strategy: str = "effective_number",
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train a PyTorch model using single-source CrossEntropyLoss weights and val_macro_f1 checkpointing."""
    set_seed(seed=seed, num_threads=4)

    weights_np = compute_class_weights(
        y_train=train_split.y,
        num_classes=num_classes,
        strategy=weight_strategy,
        beta=0.999,
        normalize_mean=True,
    )
    criterion = nn.CrossEntropyLoss(weight=to_torch_weights(weights_np, device="cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )

    train_ds = TensorDataset(
        torch.from_numpy(train_split.X),
        torch.from_numpy(train_split.y),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    labels_all = list(range(num_classes))

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            bs = xb.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        val_preds = predict_torch(model, val_split.X, batch_size=256)
        val_macro_f1 = float(
            f1_score(val_split.y, val_preds, labels=labels_all, average="macro", zero_division=0)
        )
        scheduler.step(val_macro_f1)

        if val_macro_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 5 == 0 or stale_epochs == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"    epoch {epoch:02d}/{epochs} | train_loss={running_loss / max(n_seen, 1):.4f} "
                f"| val_macro_f1={val_macro_f1:.4f} (best={best_val_f1:.4f}@{best_epoch}) | lr={cur_lr:.1e}"
            )

        if stale_epochs >= patience:
            print(f"    EarlyStopping triggered at epoch {epoch} (best_epoch={best_epoch}, best_val_macro_f1={best_val_f1:.4f})")
            break

    train_time_sec = float(time.perf_counter() - t_start)
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "train_time_sec": train_time_sec,
    }
