"""PhysGuard-CfC: Physics-Informed Reliability-Gated Channel-Decoupled Continuous-Time Network."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC
from ncps.wirings import AutoNCP


class PhysicsDecompositionFrontEnd(nn.Module):
    """Decompose raw multi-sensor streams into physical invariants and 6D symmetric quality cues."""

    def __init__(
        self,
        in_channels: int,
        mag_indices: Optional[Sequence[int]] = None,
        acc_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
        gyro_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
        use_physics_decomp: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.mag_indices: List[int] = list(mag_indices or [])
        self.acc_triads: List[Tuple[int, int, int]] = [tuple(t) for t in (acc_triads or [])]
        self.gyro_triads: List[Tuple[int, int, int]] = [tuple(t) for t in (gyro_triads or [])]
        self.use_physics_decomp = bool(use_physics_decomp)
        c_eff = self.in_channels + self.num_extra_norm_channels
        self.register_buffer("train_std_ref", torch.ones(1, c_eff, dtype=torch.float32))
        self.register_buffer("train_hf_ref", torch.full((1, c_eff), 0.5, dtype=torch.float32))

    @property
    def num_extra_norm_channels(self) -> int:
        if not self.use_physics_decomp:
            return 0
        return len(self.acc_triads) + len(self.gyro_triads)

    def _append_triad_norms(self, x: torch.Tensor) -> torch.Tensor:
        norms = []
        inv_sqrt3 = 0.57735026
        for i0, i1, i2 in self.acc_triads:
            v = x[:, :, [i0, i1, i2]]
            norms.append(torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-6) * inv_sqrt3)
        for i0, i1, i2 in self.gyro_triads:
            v = x[:, :, [i0, i1, i2]]
            norms.append(torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-6) * inv_sqrt3)
        if not norms:
            return x
        return torch.cat([x] + norms, dim=-1)

    @torch.no_grad()
    def fit_train_reference(self, X_train_np) -> None:
        """Fit baseline channel std & HF roughness strictly on S_tr (zero S_va/S_te leakage)."""
        stds, hfs = [], []
        n = len(X_train_np)
        for s in range(0, n, 1024):
            xb = torch.as_tensor(X_train_np[s : s + 1024], dtype=torch.float32)
            if not torch.isfinite(xb).all():
                xb = torch.nan_to_num(xb, nan=0.0, posinf=0.0, neginf=0.0)
            x_eff = self._append_triad_norms(xb) if self.use_physics_decomp else xb
            std_b = x_eff.std(dim=1, unbiased=False)
            dx = x_eff[:, 1:, :] - x_eff[:, :-1, :]
            dx_rms = torch.sqrt(torch.mean(dx * dx, dim=1) + 1e-8)
            hf_b = torch.log1p(dx_rms / (std_b + 1e-3))
            stds.append(std_b)
            hfs.append(hf_b)
        std_cat = torch.cat(stds, dim=0)
        hf_cat = torch.cat(hfs, dim=0)
        self.train_std_ref.copy_(torch.median(std_cat, dim=0, keepdim=True).values.clamp(min=0.05))
        self.train_hf_ref.copy_(torch.median(hf_cat, dim=0, keepdim=True).values.clamp(min=0.02))

    def _compute_channel_quality(self, x_raw_eff: torch.Tensor) -> torch.Tensor:
        """Compute 6D symmetric per-channel physical quality descriptor (B, C_eff, 6)."""
        std_ref = self.train_std_ref
        hf_ref = self.train_hf_ref

        std = x_raw_eff.std(dim=1, unbiased=False)
        dx = x_raw_eff[:, 1:, :] - x_raw_eff[:, :-1, :]
        dx_rms = torch.sqrt(torch.mean(dx * dx, dim=1) + 1e-8)
        hf_ratio = torch.log1p(dx_rms / (std + 1e-3))

        # 1. Symmetric variance anomaly (sensitive to both zeroed/dead channels and noise inflation)
        abs_log_std_dev = torch.abs(torch.log((std + 1e-4) / (std_ref + 1e-4)))
        # 2. High-frequency jitter excess above training baseline
        hf_excess = F.relu(hf_ratio - hf_ref)
        # 3. Raw first-difference roughness amplitude
        hf_raw = torch.log1p(dx_rms)
        # 4. Smooth zero-drop dead-channel indicator in [0, 1]
        zero_drop_ind = torch.exp(-std / (0.05 * std_ref + 1e-4))
        # 5. Pre-centering DC shift (ferromagnetic offset)
        dc_shift = torch.log1p(torch.abs(x_raw_eff.mean(dim=1)))
        # 6. Saturation / transient spike envelope
        max_abs = torch.log1p(torch.amax(torch.abs(x_raw_eff), dim=1))
        return torch.stack([abs_log_std_dev, hf_excess, hf_raw, zero_drop_ind, dc_shift, max_abs], dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if not self.use_physics_decomp:
            q = self._compute_channel_quality(x)
            return x, q

        # Append triad norms from uncentered signals for orientation invariance
        x_raw_eff = self._append_triad_norms(x)
        q = self._compute_channel_quality(x_raw_eff)

        # Strip DC bias strictly on magnetometer channels so constant Delta-B vanishes analytically
        if self.mag_indices:
            x_clean = x.clone()
            mag_vals = x_clean[:, :, self.mag_indices]
            x_clean[:, :, self.mag_indices] = mag_vals - mag_vals.mean(dim=1, keepdim=True)
            x_eff = self._append_triad_norms(x_clean)
        else:
            x_eff = x_raw_eff
        return x_eff, q


class ChannelDecoupledMultiScaleEncoder(nn.Module):
    """Per-channel multi-scale (k, 1) 2D encoder keeping sensor axes strictly isolated."""

    def __init__(self, num_channels: int, filter_num: int = 8, downsample_stages: int = 2, dropout: float = 0.12) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.filter_num = int(filter_num)
        self.downsample_stages = int(downsample_stages)
        f = self.filter_num
        half = f // 2

        # Kernel width 1 guarantees ZERO cross-channel leakage prior to the reliability gate,
        # while operating at full SIMD Conv2d speed on CPU/MCU.
        s1 = 2 if downsample_stages >= 3 else 1
        self.stem_s = nn.Conv2d(1, half, kernel_size=(3, 1), stride=(s1, 1), padding=(1, 0), bias=False)
        self.stem_l = nn.Conv2d(1, half, kernel_size=(7, 1), stride=(s1, 1), padding=(3, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(f)

        s2 = 2 if downsample_stages >= 1 else 1
        self.conv2 = nn.Conv2d(f, f, kernel_size=(5, 1), stride=(s2, 1), padding=(2, 0), bias=False)
        self.bn2 = nn.BatchNorm2d(f)

        s3 = 2 if downsample_stages >= 2 else 1
        self.conv3 = nn.Conv2d(f, f, kernel_size=(3, 1), stride=(s3, 1), padding=(1, 0), bias=False)
        self.bn3 = nn.BatchNorm2d(f)

        self.pool2 = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1)) if s2 == 2 else nn.Identity()
        self.pool3 = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1)) if s3 == 2 else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x_eff: torch.Tensor) -> torch.Tensor:
        # x_eff: (B, T, C_eff) -> (B, 1, T, C_eff)
        z = x_eff.unsqueeze(1)
        h1 = F.gelu(self.bn1(torch.cat([self.stem_s(z), self.stem_l(z)], dim=1)))
        h2 = F.gelu(self.bn2(self.conv2(h1)) + self.pool2(h1))
        h3 = F.gelu(self.bn3(self.conv3(h2)) + self.pool3(h2))
        h3 = self.drop(h3)
        # -> (B, T', C_eff, F)
        return h3.permute(0, 2, 3, 1).contiguous()


class ReliabilityGatedCrossSensorAttention(nn.Module):
    """Dynamic quality-gated cross-sensor self-attention with anatomical channel identity."""

    def __init__(
        self,
        num_channels: int,
        embed_dim: int = 12,
        out_dim: int = 40,
        spatial_dim: int = 12,
        num_heads: int = 4,
        use_reliability_gate: bool = True,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.embed_dim = int(embed_dim)
        self.spatial_dim = int(spatial_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.use_reliability_gate = bool(use_reliability_gate)

        self.chan_embed = nn.Parameter(torch.randn(1, 1, self.num_channels, self.embed_dim) * 0.05)
        self.gate_mlp = nn.Sequential(
            nn.Linear(6, 20),
            nn.GELU(),
            nn.Linear(20, 1),
        )
        # Explicit linear Q/K/V/O projections for clean MAC profiling and INT8 dynamic quantization
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)

        self.pool_score = nn.Linear(embed_dim, 1)
        self.spatial_proj = nn.Linear(self.num_channels * self.embed_dim, self.spatial_dim)
        self.spatial_norm = nn.LayerNorm(self.spatial_dim)
        self.fuse_proj = nn.Sequential(
            nn.Linear(embed_dim * 2 + self.spatial_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, h: torch.Tensor, q_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: (B, T', C_eff, F), q_feat: (B, C_eff, 6)
        b, t_p, c_eff, f_dim = h.shape
        if self.use_reliability_gate:
            alpha = torch.sigmoid(self.gate_mlp(q_feat)).squeeze(-1)  # (B, C_eff)
            # Decoupled forward modulation: suppresses dead channels relative to healthy ones without
            # collapsing signal amplitude when broadband noise affects all channels concurrently.
            alpha_rel = alpha / alpha.amax(dim=-1, keepdim=True).detach().clamp(min=0.15)
            w_gate = 0.35 * alpha + 0.65 * alpha_rel
        else:
            alpha = torch.ones((b, c_eff), device=h.device, dtype=h.dtype)
            w_gate = alpha

        # Inject anatomical channel identity and suppress compromised channels via w_gate
        h_gated = (h + self.chan_embed) * w_gate.unsqueeze(1).unsqueeze(-1)  # (B, T', C_eff, F)
        x_flat = h_gated.reshape(b * t_p, c_eff, f_dim)

        q = self.q_proj(x_flat).view(b * t_p, c_eff, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_flat).view(b * t_p, c_eff, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_flat).view(b * t_p, c_eff, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if self.use_reliability_gate:
            log_alpha = torch.log(alpha.clamp(min=1e-4)).repeat_interleave(t_p, dim=0)  # (B*T', C_eff)
            attn_scores = attn_scores + log_alpha.unsqueeze(1).unsqueeze(2)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(b * t_p, c_eff, f_dim)
        h_attn = self.norm1(x_flat + self.o_proj(attn_out)).view(b, t_p, c_eff, f_dim)

        if self.use_reliability_gate:
            h_attn = h_attn * w_gate.unsqueeze(1).unsqueeze(-1)

        # 1. Reliability-weighted attentive sensor aggregation
        pool_logits = self.pool_score(h_attn).squeeze(-1)  # (B, T', C_eff)
        if self.use_reliability_gate:
            pool_logits = pool_logits + torch.log(alpha.unsqueeze(1).clamp(min=1e-4))
        w_attn = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
        feat_attn = torch.sum(w_attn * h_attn, dim=2)  # (B, T', F)

        # 2. Reliability-normalized average channel summary
        alpha_norm = w_gate.unsqueeze(1) / (w_gate.sum(dim=-1, keepdim=True).unsqueeze(1) + 1e-6)
        feat_mean = torch.sum(alpha_norm.unsqueeze(-1) * h_attn, dim=2)  # (B, T', F)

        # 3. Normalized spatial identity readout (preserves Left vs Right / X vs Y vs Z without noise blow-up)
        feat_spatial = self.spatial_norm(self.spatial_proj(h_attn.reshape(b, t_p, c_eff * f_dim)))  # (B, T', S)

        seq = self.fuse_proj(torch.cat([feat_attn, feat_mean, feat_spatial], dim=-1))  # (B, T', out_dim)
        return seq, alpha


class PhysGuardCfC(nn.Module):
    """Physics-Informed Reliability-Gated Channel-Decoupled Continuous-Time Network (<160 KB FP32, <38 KB INT8)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        window_size: int = 128,
        mag_indices: Optional[Sequence[int]] = None,
        acc_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
        gyro_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
        filter_num: int = 12,
        fuse_dim: int = 40,
        spatial_dim: int = 12,
        cfc_units: int = 44,
        cfc_out: int = 26,
        dropout: float = 0.12,
        seed: int = 42,
        use_physics_decomp: bool = True,
        use_channel_decoupled: bool = True,
        use_reliability_gate: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.window_size = int(window_size)
        self.use_physics_decomp = bool(use_physics_decomp)
        self.use_channel_decoupled = bool(use_channel_decoupled)
        self.use_reliability_gate = bool(use_reliability_gate)

        self.frontend = PhysicsDecompositionFrontEnd(
            in_channels=in_channels,
            mag_indices=mag_indices,
            acc_triads=acc_triads,
            gyro_triads=gyro_triads,
            use_physics_decomp=use_physics_decomp,
        )
        c_eff = in_channels + self.frontend.num_extra_norm_channels
        self.c_eff = c_eff
        if window_size >= 160:
            ds_stages = 3  # 200 -> 25 steps (8x)
        elif window_size >= 90:
            ds_stages = 2  # 128 -> 32 steps, 100 -> 25 steps (4x)
        else:
            ds_stages = 1  # 64 -> 32 steps, 30 -> 15 steps (2x)

        if self.use_channel_decoupled:
            self.encoder = ChannelDecoupledMultiScaleEncoder(
                num_channels=c_eff,
                filter_num=filter_num,
                downsample_stages=ds_stages,
                dropout=dropout,
            )
            self.cross_attn = ReliabilityGatedCrossSensorAttention(
                num_channels=c_eff,
                embed_dim=filter_num,
                out_dim=fuse_dim,
                spatial_dim=spatial_dim,
                num_heads=4,
                use_reliability_gate=use_reliability_gate,
            )
            self.coupled_stem = None
        else:
            # Coupled 1D ablation stem (matched width) when channel-decoupled encoder is off
            self.encoder = None
            self.cross_attn = None
            s2 = 2 if ds_stages >= 2 else 1
            s3 = 2 if ds_stages >= 3 else 1
            self.coupled_stem = nn.Sequential(
                nn.Conv1d(c_eff, 24, kernel_size=5, padding=2),
                nn.BatchNorm1d(24),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Conv1d(24, fuse_dim, kernel_size=5, stride=s2, padding=2),
                nn.BatchNorm1d(fuse_dim),
                nn.GELU(),
                nn.MaxPool1d(s3) if s3 == 2 else nn.Identity(),
                nn.Dropout(dropout),
            )

        wiring = AutoNCP(units=cfc_units, output_size=cfc_out, sparsity_level=0.5, seed=seed)
        self.cfc = CfC(fuse_dim, wiring, batch_first=True, return_sequences=True)
        self.temp_attn = nn.Sequential(
            nn.Linear(cfc_out, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(cfc_out),
            nn.Dropout(dropout),
            nn.Linear(cfc_out, num_classes),
        )

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x_eff, q_feat = self.frontend(x)
        if self.use_channel_decoupled:
            h_dec = self.encoder(x_eff)
            seq, alpha = self.cross_attn(h_dec, q_feat)
        else:
            seq = self.coupled_stem(x_eff.transpose(1, 2)).transpose(1, 2)
            alpha = torch.ones((x.size(0), self.c_eff), device=x.device, dtype=x.dtype)

        cfc_seq, _ = self.cfc(seq)
        w_t = torch.softmax(self.temp_attn(cfc_seq), dim=1)
        ctx = 0.6 * torch.sum(w_t * cfc_seq, dim=1) + 0.4 * cfc_seq[:, -1, :]
        logits = self.head(ctx)

        alpha_prob = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-8)
        gate_entropy = -torch.sum(alpha_prob * torch.log(alpha_prob + 1e-8), dim=-1)
        return logits, {"alpha": alpha, "gate_entropy": gate_entropy}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_aux(x)
        return logits
