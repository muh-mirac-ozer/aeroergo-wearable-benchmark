"""2021-2025 Lightweight SOTA HAR Baselines: AttendAndDiscriminate, ModernTCNLite, HARTLite, ResNet1DSE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttendAndDiscriminate(nn.Module):
    """Lightweight PyTorch Attend-and-Discriminate (Abedin et al., IMWUT 2021)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        conv_dim: int = 32,
        gru_dim: int = 48,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, conv_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(conv_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(conv_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(conv_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        # Channel attention squeeze-and-excite across temporal conv channels
        self.se = nn.Sequential(
            nn.Linear(conv_dim, conv_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(conv_dim // 2, conv_dim),
            nn.Sigmoid(),
        )
        self.gru = nn.GRU(conv_dim, gru_dim, num_layers=1, batch_first=True)
        # Temporal self-attention
        self.q_proj = nn.Linear(gru_dim, gru_dim)
        self.k_proj = nn.Linear(gru_dim, gru_dim)
        self.v_proj = nn.Linear(gru_dim, gru_dim)
        self.temp_score = nn.Sequential(
            nn.Linear(gru_dim, gru_dim // 2),
            nn.Tanh(),
            nn.Linear(gru_dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Dropout(dropout),
            nn.Linear(gru_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))  # (B, D, T/4)
        se_w = self.se(h.mean(dim=-1)).unsqueeze(-1)
        h = (h * se_w).transpose(1, 2)    # (B, T/4, D)
        g, _ = self.gru(h)
        q, k, v = self.q_proj(g), self.k_proj(g), self.v_proj(g)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (g.size(-1) ** 0.5), dim=-1)
        g_att = g + torch.bmm(attn, v)
        w = torch.softmax(self.temp_score(g_att), dim=1)
        ctx = torch.sum(w * g_att, dim=1)
        return self.head(ctx)


class _ModernTCNBlock(nn.Module):
    """Depthwise large-kernel conv + channel-wise ConvFFN (Luo & Wang, ICLR 2024)."""

    def __init__(self, d_model: int, kernel_size: int = 15, expand_ratio: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=d_model, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * expand_ratio, kernel_size=1)
        self.pw2 = nn.Conv1d(d_model * expand_ratio, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.dw(x))
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + self.drop(h)


class ModernTCNLite(nn.Module):
    """Lightweight ModernTCN adaptation (ICLR 2024) for wearable IMU windows (<120 KB FP32)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        d_model: int = 48,
        patch_size: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=patch_size, stride=patch_size, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.block1 = _ModernTCNBlock(d_model, kernel_size=13, expand_ratio=2, dropout=dropout)
        self.block2 = _ModernTCNBlock(d_model, kernel_size=9, expand_ratio=2, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = self.block2(self.block1(h))
        return self.head(h.mean(dim=-1))


class HARTLite(nn.Module):
    """Lightweight Human Activity Recognition Transformer (Ek et al., 2023 adaptation, <160 KB)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        d_model: int = 48,
        num_heads: int = 4,
        patch_size: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=patch_size, stride=patch_size, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        # Learnable positional bias up to 128 tokens (T up to 512)
        self.pos_emb = nn.Parameter(torch.zeros(1, 128, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _encode_layer(self, z: torch.Tensor) -> torch.Tensor:
        b, n, d = z.shape
        h = self.norm1(z)
        q = self.q_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5), dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, n, d)
        z = z + self.o_proj(out)
        z = z + self.ffn(self.norm2(z))
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x.transpose(1, 2)).transpose(1, 2)  # (B, N, D)
        n = h.size(1)
        h = h + self.pos_emb[:, :n, :]
        h = self._encode_layer(h)
        h = self._encode_layer(h)
        return self.head(h.mean(dim=1))


class _SEBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, reduction: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = nn.Sequential(
            nn.Linear(out_ch, max(4, out_ch // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(4, out_ch // reduction), out_ch),
            nn.Sigmoid(),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        w = self.se(h.mean(dim=-1)).unsqueeze(-1)
        return F.relu(h * w + self.shortcut(x), inplace=True)


class ResNet1DSE(nn.Module):
    """Compact 1D ResNet with Squeeze-and-Excitation channel recalibration."""

    def __init__(self, in_channels: int, num_classes: int, base_ch: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.layer1 = _SEBlock1D(base_ch, base_ch, stride=2)
        self.layer2 = _SEBlock1D(base_ch, base_ch * 2, stride=2)
        self.head = nn.Sequential(
            nn.LayerNorm(base_ch * 2),
            nn.Dropout(dropout),
            nn.Linear(base_ch * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = self.layer2(self.layer1(h))
        return self.head(h.mean(dim=-1))
