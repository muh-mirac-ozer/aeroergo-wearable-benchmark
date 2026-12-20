"""V2 Training Engine with Train-Only Physics-Guided Perturbation Consistency & Gate Supervision."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.base import SplitData
from src.data.weights import compute_class_weights, to_torch_weights
from src.training.trainer import predict_torch, set_seed


def _generate_train_perturbation_batch(
    xb: torch.Tensor,
    mag_indices: Sequence[int],
    p_noise: float = 0.5,
    p_dropout: float = 0.4,
    p_channel_drop: float = 0.35,
    p_mag_bias: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate physics-informed perturbed training views STRICTLY on training mini-batches (vectorized)."""
    b, t, c = xb.shape
    dev = xb.device
    x_p = xb.clone()
    corrupted = torch.zeros((b, c), device=dev, dtype=xb.dtype)

    # 1. Batched Gaussian sensor jitter (broadband or random channel subset, covering heavy field noise)
    apply_noise = torch.rand(b, device=dev) < p_noise
    if apply_noise.any():
        sigma = torch.empty((b, 1, 1), device=dev).uniform_(0.15, 1.05)
        broadband = (torch.rand((b, 1, 1), device=dev) < 0.55)
        ch_mask = torch.where(
            broadband.expand(b, 1, c),
            torch.ones((b, 1, c), device=dev, dtype=xb.dtype),
            (torch.rand((b, 1, c), device=dev) < 0.35).to(xb.dtype),
        )
        noise = torch.randn_like(x_p) * sigma * torch.where(broadband, 1.0, 1.2)
        noise_scale = apply_noise.view(b, 1, 1).to(xb.dtype)
        x_p = x_p + noise * ch_mask * noise_scale
        # Gate target: suppress BOTH localized channel jitter and broadband sigma>=0.25 noise
        corr_subset = apply_noise.unsqueeze(1) & (~broadband.squeeze(1)) & (ch_mask.squeeze(1) > 0.5) & (sigma.squeeze(1) >= 0.25)
        corr_broad = apply_noise.unsqueeze(1) & broadband.squeeze(1) & (sigma.squeeze(1) >= 0.25)
        corrupted = torch.maximum(corrupted, (corr_subset | corr_broad).to(xb.dtype))

    # 2. Vectorized causal ZOH packet dropout (10%-30% samples held via cummax)
    apply_zoh = (torch.rand(b, device=dev) < p_dropout) & (t > 4)
    if apply_zoh.any():
        drop_rates = torch.empty((b, 1), device=dev).uniform_(0.10, 0.30)
        keep_mask = torch.rand((b, t), device=dev) >= drop_rates
        keep_mask[~apply_zoh, :] = True
        keep_mask[:, 0] = True
        t_idx = torch.arange(t, device=dev).unsqueeze(0).expand(b, t)
        hold_idx, _ = torch.cummax(torch.where(keep_mask, t_idx, torch.zeros_like(t_idx)), dim=1)
        x_p = torch.gather(x_p, 1, hold_idx.unsqueeze(-1).expand_as(x_p))

    # 3. Complete channel/sensor triad dropout (simulates dead IMU / cable disconnect)
    apply_drop = (torch.rand(b, device=dev) < p_channel_drop) & (c >= 3)
    if apply_drop.any():
        drop_mask = torch.zeros((b, c), device=dev, dtype=torch.bool)
        if c >= 6:
            starts = torch.randint(0, c - 2, (b,), device=dev)
            offsets = torch.arange(3, device=dev).unsqueeze(0)
            drop_mask.scatter_(1, starts.unsqueeze(1) + offsets, True)
        else:
            drop_mask[:, 0] = True
        drop_mask = drop_mask & apply_drop.unsqueeze(1)
        x_p = x_p.masked_fill(drop_mask.unsqueeze(1), 0.0)
        corrupted = torch.maximum(corrupted, drop_mask.to(xb.dtype))

    # 4. Ferromagnetic DC bias on magnetometer channels (normalized coordinates)
    if mag_indices:
        apply_mag = torch.rand(b, device=dev) < p_mag_bias
        if apply_mag.any():
            m_idx = torch.as_tensor(list(mag_indices), device=dev, dtype=torch.long)
            signs = torch.randint(0, 2, (b, len(m_idx)), device=dev).to(xb.dtype) * 2.0 - 1.0
            bias = torch.empty((b, len(m_idx)), device=dev, dtype=xb.dtype).uniform_(2.0, 12.0) * signs
            bias = bias * apply_mag.unsqueeze(1).to(xb.dtype)
            x_p[:, :, m_idx] = x_p[:, :, m_idx] + bias.unsqueeze(1)
            corrupted[:, m_idx] = torch.maximum(corrupted[:, m_idx], apply_mag.unsqueeze(1).to(xb.dtype))

    return x_p, corrupted


def train_physguard_model(
    model: nn.Module,
    train_split: SplitData,
    val_split: SplitData,
    num_classes: int,
    mag_indices: Sequence[int] = (),
    weight_strategy: str = "effective_number",
    use_perturbation_consistency: bool = True,
    lambda_cons: float = 0.20,
    lambda_gate: float = 0.15,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
    num_threads: int = 4,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train PhysGuardCfC with S_tr-fit physical reference, 28% clean warmup, CosineAnnealingLR, and gate BCE."""
    set_seed(seed=seed, num_threads=num_threads)

    if hasattr(model, "frontend") and hasattr(model.frontend, "fit_train_reference"):
        model.frontend.fit_train_reference(train_split.X)

    weights_np = compute_class_weights(
        y_train=train_split.y,
        num_classes=num_classes,
        strategy=weight_strategy,
        beta=0.999,
        normalize_mean=True,
    )
    criterion = nn.CrossEntropyLoss(weight=to_torch_weights(weights_np, device="cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=2e-4
    )

    train_ds = TensorDataset(torch.from_numpy(train_split.X), torch.from_numpy(train_split.y))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)

    best_val_score = -1e9
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    labels_all = list(range(num_classes))
    val_labels_present = np.unique(val_split.y)
    c_orig = train_split.X.shape[-1]
    warmup_epochs = max(3, int(round(0.28 * epochs)))
    ramp_epochs = max(1, int(round(0.35 * epochs)))

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        is_warmup = epoch <= warmup_epochs
        ramp = 0.0 if is_warmup else min(1.0, float(epoch - warmup_epochs) / float(ramp_epochs))
        if epoch == warmup_epochs + 1 and use_perturbation_consistency:
            # Ensure saved checkpoint reflects post-warmup consistency-trained model
            best_val_score = -1e9
            best_val_f1 = -1.0
            stale_epochs = 0

        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if hasattr(model, "forward_with_aux") and use_perturbation_consistency:
                logits_c, aux_c = model.forward_with_aux(xb)
                loss_ce = criterion(logits_c, yb)
                alpha_c = aux_c["alpha"][:, :c_orig].clamp(1e-4, 1.0 - 1e-4)

                if is_warmup:
                    # Pure clean warmup for classifier boundaries; train gate_mlp cheaply on frontend cues
                    x_pert_g, corr_mask_g = _generate_train_perturbation_batch(xb, mag_indices=mag_indices)
                    with torch.no_grad():
                        _, q_pert_g = model.frontend(x_pert_g)
                    alpha_pg = torch.sigmoid(model.cross_attn.gate_mlp(q_pert_g)).squeeze(-1)[:, :c_orig].clamp(1e-4, 1.0 - 1e-4)
                    target_pg = 0.90 - 0.80 * corr_mask_g
                    loss_gate = 0.5 * (
                        F.binary_cross_entropy(alpha_c, torch.full_like(alpha_c, 0.90))
                        + F.binary_cross_entropy(alpha_pg, target_pg)
                    )
                    loss = loss_ce + lambda_gate * loss_gate
                else:
                    x_pert, corr_mask = _generate_train_perturbation_batch(xb, mag_indices=mag_indices)
                    b_half = max(1, xb.size(0) // 2)
                    logits_p, aux_p_half = model.forward_with_aux(x_pert[:b_half])
                    loss_ce_p = criterion(logits_p, yb[:b_half])

                    p_clean = F.softmax(logits_c[:b_half].detach(), dim=-1)
                    log_p_pert = F.log_softmax(logits_p, dim=-1)
                    loss_kl = F.kl_div(log_p_pert, p_clean, reduction="batchmean")

                    # Full-batch cheap gate BCE supervision + half-batch heavy forward consistency
                    if xb.size(0) > b_half:
                        with torch.no_grad():
                            _, q_pert_rest = model.frontend(x_pert[b_half:])
                        alpha_p_rest = torch.sigmoid(model.cross_attn.gate_mlp(q_pert_rest)).squeeze(-1)
                        alpha_p = torch.cat([aux_p_half["alpha"], alpha_p_rest], dim=0)[:, :c_orig].clamp(1e-4, 1.0 - 1e-4)
                    else:
                        alpha_p = aux_p_half["alpha"][:, :c_orig].clamp(1e-4, 1.0 - 1e-4)
                    target_p = 0.90 - 0.80 * corr_mask
                    loss_gate = 0.5 * (
                        F.binary_cross_entropy(alpha_c, torch.full_like(alpha_c, 0.90))
                        + F.binary_cross_entropy(alpha_p, target_p)
                    )
                    loss = (
                        loss_ce
                        + (0.30 * ramp) * loss_ce_p
                        + (min(0.25, lambda_cons) * ramp) * loss_kl
                        + lambda_gate * loss_gate
                    )
            else:
                logits_c = model(xb)
                loss = criterion(logits_c, yb)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite V2 training loss at epoch {epoch}: {loss.item()}")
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
        val_recalls = recall_score(val_split.y, val_preds, labels=val_labels_present, average=None, zero_division=0)
        val_min_rec = float(np.min(val_recalls)) if len(val_recalls) else 0.0
        val_score = val_macro_f1 + 0.08 * min(val_min_rec, 0.50) - (0.05 if val_min_rec == 0.0 else 0.0)
        scheduler.step()

        # In warmup, allow best checkpoint updates; once post-warmup phase begins, track post-warmup convergence too
        if val_score > best_val_score + 1e-4:
            best_val_score = val_score
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 5 == 0 or stale_epochs == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"    epoch {epoch:02d}/{epochs} | loss={running_loss / max(n_seen, 1):.4f} "
                f"| val_F1={val_macro_f1:.4f} minR={val_min_rec:.3f} (best={best_val_f1:.4f}@{best_epoch}) | lr={cur_lr:.1e}"
            )

        if stale_epochs >= patience and epoch >= warmup_epochs + 3:
            print(f"    EarlyStopping @ epoch {epoch} (best={best_val_f1:.4f}@{best_epoch})")
            break

    train_time_sec = float(time.perf_counter() - t_start)
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "train_time_sec": train_time_sec,
    }
