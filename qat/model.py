"""Qwen3.5 text blocks in PyTorch, read directly from GGUF. Full sequences, no cache."""
import math

import gguf
import numpy as np
import torch
import torch.nn.functional as F


class Weights:
    """Memory-mapped GGUF tensors, dequantized one at a time."""

    def __init__(self, path):
        self.path = path
        reader = gguf.GGUFReader(path)
        self.tensors = {t.name: t for t in reader.tensors}
        self.layers = reader.get_field("qwen35.block_count").contents()
        self.full = [f"blk.{i}.attn_q.weight" in self.tensors for i in range(self.layers)]

    def load(self, name, device="cuda", dtype=torch.float32):
        t = self.tensors[name]
        shape = t.shape[::-1].tolist()
        if t.tensor_type.name == "BF16":
            x = torch.from_numpy(np.array(t.data)).view(torch.bfloat16)
        elif t.tensor_type.name == "F32":
            x = torch.from_numpy(np.array(t.data))
        else:
            rows = t.data.reshape(shape[0], -1)
            x = torch.from_numpy(np.concatenate([gguf.dequantize(rows[i:i+4096], t.tensor_type)
                                                 for i in range(0, len(rows), 4096)]))
        return x.reshape(shape).to(device, dtype)

    def block(self, i, skip=(), device="cuda"):
        prefix = f"blk.{i}."
        return {n[len(prefix):].removesuffix(".weight"): self.load(n, device) for n in self.tensors
                if n.startswith(prefix) and not any(s in n for s in skip)}


def project(weight, x):
    return F.linear(x, weight)


def rms(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rope(x, base=1e7, dims=64):
    """Text positions: all three M-RoPE sections are equal. Only 64 of 256 dims rotate."""
    half = dims // 2
    freq = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angle = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * freq
    cos, sin = angle.cos(), angle.sin()
    a, b, rest = x[..., :half], x[..., half:dims], x[..., dims:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, rest], -1)


def attention(w, x, linear=project):
    B, T, _ = x.shape
    q, gate = linear(w["attn_q"], x).view(B, T, 16, 2, 256).unbind(3)
    k = linear(w["attn_k"], x).view(B, T, 4, 256)
    v = linear(w["attn_v"], x).view(B, T, 4, 256).transpose(1, 2)
    q = rope(rms(q, w["attn_q_norm"]).transpose(1, 2))
    k = rope(rms(k, w["attn_k_norm"]).transpose(1, 2))
    k, v = (t.repeat_interleave(4, 1) for t in (k, v))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
    return linear(w["attn_output"], (y * gate.sigmoid()).reshape(B, T, -1))


def delta_scan(q, k, v, log_decay, beta):
    """Whole-sequence solution of the gated delta recurrence, starting from a zero state.

    S_t = g_t S_{t-1} + u_t k_t^T with u_t = b_t (v_t - g_t S_{t-1} k_t) gives the unit lower
    triangular system (I + diag(b) L) U = diag(b) V, where L_ti = (A_t / A_i) k_i.k_t for i < t.
    Shapes: q, k, v [N, T, 128], log_decay and beta [N, T].
    """
    total = log_decay.cumsum(-1)
    ratio = (total[:, :, None] - total[:, None]).clamp_max(0).exp()  # A_t / A_i, used for i <= t
    system = (k @ k.mT * ratio * beta[..., None]).tril_(-1)
    u = torch.linalg.solve_triangular(system, v * beta[..., None], upper=False, unitriangular=True)
    return (q @ k.mT * ratio).tril_() @ u


def delta_net(w, x, linear=project):
    B, T, _ = x.shape
    qkv = linear(w["attn_qkv"], x).transpose(1, 2)
    kernel = w["ssm_conv1d"]
    qkv = F.silu(F.conv1d(F.pad(qkv, (3, 0)), kernel[:, None], groups=len(kernel))).transpose(1, 2)
    q, k, v = qkv.split([2048, 2048, 4096], -1)
    q, k = (F.normalize(t.reshape(B, T, 16, 128), dim=-1, eps=1e-6).repeat(1, 1, 2, 1) for t in (q, k))
    v = v.reshape(B, T, 32, 128)
    beta = F.linear(x, w["ssm_beta"]).sigmoid()
    log_decay = F.softplus(F.linear(x, w["ssm_alpha"]) + w["ssm_dt.bias"]) * w["ssm_a"]
    q, k, v = (t.transpose(1, 2).reshape(B * 32, T, 128) for t in (q, k, v))
    log_decay, beta = (t.transpose(1, 2).reshape(B * 32, T) for t in (log_decay, beta))
    y = delta_scan(q, k, v, log_decay, beta).view(B, 32, T, 128).transpose(1, 2) / math.sqrt(128)
    z = linear(w["attn_gate"], x).view(B, T, 32, 128)
    return linear(w["ssm_out"], (rms(y, w["ssm_norm"]) * F.silu(z)).reshape(B, T, -1))


def mixer(w, x, linear=project):
    """Attention or delta-net half of a block, residual included."""
    y = rms(x, w["attn_norm"])
    return x + (attention if "attn_q" in w else delta_net)(w, y, linear)


def ffn(x, norm, gate, up, down, linear=project):
    y = rms(x, norm)
    return x + linear(down, F.silu(linear(gate, y)) * linear(up, y))


def block(w, x, linear=project):
    """linear(weight, input) lets a quantized model pass its own weight handles."""
    return ffn(mixer(w, x, linear), w["post_attention_norm"], w["ffn_gate"], w["ffn_up"], w["ffn_down"], linear)
