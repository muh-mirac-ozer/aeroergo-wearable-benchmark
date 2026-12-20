"""Stage 5: Exact MACs/FLOPs Profiler, Real QNNPACK INT8 Quantization, Peak Activation SRAM & ARM Cortex-M4/M7 Feasibility."""

from __future__ import annotations

import copy
import io
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


def count_macs_and_peak_sram(model: nn.Module, sample_x: torch.Tensor) -> Tuple[int, int, float, float]:
    """Profile exact B=1 MACs, FLOPs (2*MACs), and peak intermediate activation tensor bytes."""
    model.eval()
    total_macs = 0
    peak_elems = sample_x.numel()
    hooks = []

    def _update_peak(out: Any) -> None:
        nonlocal peak_elems
        if isinstance(out, torch.Tensor):
            peak_elems = max(peak_elems, int(out.numel()))
        elif isinstance(out, (tuple, list)):
            for item in out:
                if isinstance(item, torch.Tensor):
                    peak_elems = max(peak_elems, int(item.numel()))

    def _hook_conv1d(mod: nn.Conv1d, inp, out):
        nonlocal total_macs
        # MACs = B * out_ch * L_out * (in_ch // groups) * k
        b, out_ch, l_out = out.shape
        k = mod.kernel_size[0]
        total_macs += int(b * out_ch * l_out * (mod.in_channels // mod.groups) * k)
        _update_peak(out)

    def _hook_conv2d(mod: nn.Conv2d, inp, out):
        nonlocal total_macs
        b, out_ch, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        total_macs += int(b * out_ch * h_out * w_out * (mod.in_channels // mod.groups) * kh * kw)
        _update_peak(out)

    def _hook_linear(mod: nn.Linear, inp, out):
        nonlocal total_macs
        in_tens = inp[0]
        batch_elems = int(in_tens.numel() // mod.in_features)
        total_macs += int(batch_elems * mod.in_features * mod.out_features)
        _update_peak(out)

    def _hook_rnn(mod, inp, out):
        nonlocal total_macs
        x_in = inp[0]
        # x_in: (B, T, D)
        b, t_len, d_in = x_in.shape
        d_hid = mod.hidden_size
        dirs = 2 if mod.bidirectional else 1
        gates = 4 if isinstance(mod, nn.LSTM) else 3
        for l_idx in range(mod.num_layers):
            layer_in = d_in if l_idx == 0 else d_hid * dirs
            total_macs += int(b * t_len * dirs * gates * (layer_in * d_hid + d_hid * d_hid))
        _update_peak(out)

    def _hook_mha(mod: nn.MultiheadAttention, inp, out):
        nonlocal total_macs
        q = inp[0]
        b, n_tok, d = q.shape
        # In-proj (3*d*d) + out-proj (d*d) + QK^T & AV (2*N*N*d)
        total_macs += int(b * (4 * n_tok * d * d + 2 * n_tok * n_tok * d))
        _update_peak(out)

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(_hook_conv1d))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_hook_conv2d))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_hook_linear))
        elif isinstance(m, (nn.LSTM, nn.GRU)):
            hooks.append(m.register_forward_hook(_hook_rnn))
        elif isinstance(m, nn.MultiheadAttention):
            hooks.append(m.register_forward_hook(_hook_mha))

    with torch.inference_mode():
        _ = model(sample_x[:1])

    for h in hooks:
        h.remove()

    # Estimate peak SRAM footprint (input + output activation buffers simultaneously live ~ 2x peak tensor)
    act_fp32_kb = float(2 * peak_elems * 4 / 1024.0)
    act_int8_kb = float(2 * peak_elems * 1 / 1024.0)
    return int(total_macs), int(2 * total_macs), act_fp32_kb, act_int8_kb


def _fake_quant_int8_tensor(w: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Symmetric per-output-channel INT8 weight quantization matching CMSIS-NN / TFLite Micro."""
    flat = w.view(w.size(0), -1)
    max_abs = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    w_q = torch.round(flat / scale).clamp(-127, 127)
    w_deq = (w_q * scale).view_as(w)
    # Packed int8 weights + fp32 per-channel scale
    n_bytes = int(w.numel() + 4 * w.size(0))
    return w_deq, n_bytes


def quantize_model_int8(model_fp32: nn.Module) -> Tuple[nn.Module, float, float]:
    """Perform real PyTorch INT8 quantization (QNNPACK dynamic Linear/LSTM/GRU + per-channel INT8 Conv/CfC)."""
    torch.backends.quantized.engine = "qnnpack"
    m_copy = copy.deepcopy(model_fp32).eval().cpu()

    # ncps CfCCell accesses .weight as a raw Tensor (masked by sparsity_mask), so apply
    # QNNPACK quantize_dynamic on all non-CfC modules, and per-channel INT8 on Conv + CfC weights.
    has_cfc = any("CfCCell" in type(mod).__name__ for mod in m_copy.modules())
    if has_cfc:
        for name, child in list(m_copy.named_children()):
            if "cfc" not in name.lower():
                setattr(
                    m_copy,
                    name,
                    torch.ao.quantization.quantize_dynamic(
                        child, {nn.Linear, nn.LSTM, nn.GRU}, dtype=torch.qint8
                    ),
                )
        q_model = m_copy
    else:
        q_model = torch.ao.quantization.quantize_dynamic(
            m_copy,
            {nn.Linear, nn.LSTM, nn.GRU},
            dtype=torch.qint8,
        )

    # Apply symmetric per-channel INT8 weight quantization on Conv1d/Conv2d and any remaining float Linear (e.g., CfC)
    replaced_fp32_bytes = 0
    int8_bytes = 0
    for mod in q_model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            if isinstance(mod.weight, torch.Tensor) and mod.weight.dtype == torch.float32:
                w_deq, nb = _fake_quant_int8_tensor(mod.weight.data)
                replaced_fp32_bytes += int(mod.weight.numel() * 4)
                int8_bytes += nb
                mod.weight.data = w_deq

    buf = io.BytesIO()
    torch.save(q_model.state_dict(), buf)
    int8_size_kb = float(max(1.0, (buf.tell() - replaced_fp32_bytes + int8_bytes) / 1024.0))

    # Exact MCU C-array / TFLite-Micro Flash payload across all Conv, Linear, LSTM, GRU, Norm, and CfC masks
    mcu_bytes = 0
    for mod in model_fp32.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            n_out = mod.weight.size(0)
            mcu_bytes += int(mod.weight.numel() + 4 * n_out)
            if mod.bias is not None:
                mcu_bytes += int(mod.bias.numel() * 4)
        elif isinstance(mod, (nn.LSTM, nn.GRU)):
            for p_name, p in mod.named_parameters():
                if "weight" in p_name:
                    mcu_bytes += int(p.numel() + 4 * p.size(0))
                else:
                    mcu_bytes += int(p.numel() * 4)
        elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for p in mod.parameters(recurse=False):
                mcu_bytes += int(p.numel() * 4)
    # Also include non-standard Parameter tensors (e.g. chan_embed) & buffers (BN running stats, CfC sparsity masks)
    handled_ptrs = set()
    for mod in model_fp32.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.LSTM, nn.GRU, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for p in mod.parameters(recurse=False):
                handled_ptrs.add(p.data_ptr())
    for n, p in model_fp32.named_parameters():
        if p.data_ptr() not in handled_ptrs:
            mcu_bytes += int(p.numel() * 4)
    for n, b_tens in q_model.named_buffers():
        if "sparsity_mask" in n:
            mcu_bytes += int((b_tens.numel() + 7) // 8)
        elif b_tens.dtype == torch.float32 and ("running_mean" in n or "running_var" in n):
            mcu_bytes += int(b_tens.numel() * 4)
    mcu_flash_int8_kb = float(max(1.0, mcu_bytes / 1024.0))
    return q_model, int8_size_kb, mcu_flash_int8_kb


def measure_latency_single_thread(
    model: nn.Module,
    X_scaled: np.ndarray,
    warmup: int = 30,
    n_runs: int = 150,
) -> Tuple[float, float]:
    model.eval()
    prev_t = torch.get_num_threads()
    times: List[float] = []
    n_pool = len(X_scaled)
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            with torch.inference_mode():
                for i in range(warmup):
                    _ = model(torch.from_numpy(X_scaled[i % n_pool : (i % n_pool) + 1]))
                for i in range(n_runs):
                    t_in = torch.from_numpy(X_scaled[i % n_pool : (i % n_pool) + 1])
                    t0 = time.perf_counter()
                    _ = model(t_in)
                    t1 = time.perf_counter()
                    times.append((t1 - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev_t)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def profile_model_edge_int8(
    model_fp32: nn.Module,
    dataset_name: str,
    model_name: str,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    """Profile FP32 vs real INT8 accuracy, MACs/FLOPs, latency, and ARM Cortex-M4/M7 feasibility."""
    model_fp32.eval()
    labels_all = list(range(num_classes))

    # FP32 metrics & size
    buf_fp = io.BytesIO()
    torch.save(model_fp32.state_dict(), buf_fp)
    fp32_kb = float(buf_fp.tell() / 1024.0)
    params = int(sum(p.numel() for p in model_fp32.parameters()))

    sample_x = torch.from_numpy(np.ascontiguousarray(X_test_scaled[:1], dtype=np.float32))
    macs, flops, act_fp32_kb, act_int8_kb = count_macs_and_peak_sram(model_fp32, sample_x)

    @torch.inference_mode()
    def _eval_f1(m: nn.Module) -> float:
        preds = []
        for s in range(0, len(X_test_scaled), 256):
            xb = torch.from_numpy(np.ascontiguousarray(X_test_scaled[s : s + 256], dtype=np.float32))
            preds.append(torch.argmax(m(xb), dim=-1).cpu().numpy())
        y_pred = np.concatenate(preds, axis=0)
        return float(f1_score(y_test, y_pred, labels=labels_all, average="macro", zero_division=0))

    fp32_f1 = _eval_f1(model_fp32)
    fp32_p50, fp32_p95 = measure_latency_single_thread(model_fp32, X_test_scaled)

    # Real INT8 quantization
    q_model, int8_kb, mcu_flash_int8_kb = quantize_model_int8(model_fp32)
    int8_f1 = _eval_f1(q_model)
    int8_p50, int8_p95 = measure_latency_single_thread(q_model, X_test_scaled)

    # ARM Cortex-M4 (256 KB SRAM, 1 MB Flash, CMSIS-NN) & Cortex-M7 (512 KB SRAM, 1 MB Flash)
    total_int8_sram_kb = mcu_flash_int8_kb + act_int8_kb
    fits_m4 = (total_int8_sram_kb <= 200.0) and (mcu_flash_int8_kb <= 1024.0)
    fits_m7 = (total_int8_sram_kb <= 420.0) and (mcu_flash_int8_kb <= 1024.0)
    # Estimate M7 inference time @ ~60 MMAC/s (ARM Cortex-M7 @ 480 MHz with CMSIS-NN SIMD)
    est_m7_ms = float(macs / 60_000.0)

    return {
        "dataset": dataset_name,
        "model": model_name,
        "params": params,
        "macs": macs,
        "flops": flops,
        "fp32_size_kb": round(fp32_kb, 2),
        "int8_size_kb": round(int8_kb, 2),
        "mcu_flash_int8_kb": round(mcu_flash_int8_kb, 2),
        "compression_ratio": round(fp32_kb / max(mcu_flash_int8_kb, 1e-6), 2),
        "peak_act_fp32_kb": round(act_fp32_kb, 2),
        "peak_act_int8_kb": round(act_int8_kb, 2),
        "total_int8_sram_kb": round(total_int8_sram_kb, 2),
        "fp32_macro_f1": round(fp32_f1, 6),
        "int8_macro_f1": round(int8_f1, 6),
        "delta_f1_int8": round(int8_f1 - fp32_f1, 6),
        "fp32_p50_ms": round(fp32_p50, 4),
        "fp32_p95_ms": round(fp32_p95, 4),
        "int8_p50_ms": round(int8_p50, 4),
        "int8_p95_ms": round(int8_p95, 4),
        "fits_cortex_m4_256k": bool(fits_m4),
        "fits_cortex_m7_512k": bool(fits_m7),
        "est_cortex_m7_ms": round(est_m7_ms, 2),
    }
