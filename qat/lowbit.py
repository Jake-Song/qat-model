"""GGUF Q3_K, Q2_K and TQ1_0 grids, shared by PTQ, GPTQ and STE training.

All codes here are unsigned. A weight is scale * code - low, including Q3_K
(where scale can be negative) and ternary (where low == scale).
"""
from dataclasses import dataclass

import gguf
import numpy as np
import torch

FORMATS = {"int3": "Q3_K", "int2": "Q2_K", "ternary": "TQ1_0"}
LIMIT = {"int3": 7, "int2": 3, "ternary": 2}


def block_bytes(kind):
    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[FORMATS[kind]]][1]


def _join_bits(x, bits):
    """Each output byte takes the same column of consecutive planes, low bits first."""
    out = x[:, 0]
    for j in range(1, x.shape[1]):
        out = out | (x[:, j] << (bits * j))
    return out


def _planes(x, bits):
    return torch.stack([(x >> j) & ((1 << bits) - 1) for j in range(0, 8, bits)], 1)


def _trits(x):
    # GGML encodes ceil(256 * base3 / 243). The last four bytes have a zero fifth trit.
    v = x[:, 0].int()
    for j in range(1, 5):
        v = v * 3 + (x[:, j] if j < x.shape[1] else 0)
    return ((v * 256 + 242) // 243).byte()


def _untrits(x, count):
    # The first multiplication intentionally wraps modulo 256 in uint8.
    return torch.cat([(((x * (3 ** j)).int() * 3) >> 8).byte() for j in range(count)], 1)


@dataclass
class Grid:
    kind: str
    header: torch.Tensor  # metadata only, in GGML byte order
    scale: torch.Tensor   # [blocks, 16, 1] or [blocks, 1, 1]
    low: torch.Tensor

    def position(self, weight):
        w = weight.reshape(*self.scale.shape[:2], -1)
        return torch.where(self.scale != 0, (w + self.low) / self.scale, 0.)

    def pack(self, codes, rows):
        q = codes.reshape(len(self.header), 256)
        if not ((q >= 0) & (q <= LIMIT[self.kind]) & (q == q.round())).all():
            raise ValueError("invalid low-bit codes")
        q = q.byte()
        if self.kind == "ternary":
            parts = [_trits(q[:, :160].reshape(-1, 5, 32)), _trits(q[:, 160:240].reshape(-1, 5, 16)),
                     _trits(q[:, 240:].reshape(-1, 4, 4)), self.header]
        else:
            lo = _join_bits((q & 3).reshape(-1, 4, 32), 2).reshape(-1, 64)
            if self.kind == "int3":
                parts = [_join_bits((q >> 2).reshape(-1, 8, 32), 1), lo, self.header]
            else:
                parts = [self.header[:, :16], lo, self.header[:, 16:]]
        return torch.cat(parts, 1).reshape(rows, -1).cpu().numpy()


def unpack(kind, data, device="cpu"):
    if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] % block_bytes(kind):
        raise ValueError("bad packed matrix")
    b = torch.as_tensor(data, device=device).reshape(-1, block_bytes(kind))
    if kind == "ternary":
        d = b[:, 52:].contiguous().view(torch.float16).float()[:, :, None]
        q = torch.cat([_untrits(b[:, :32], 5), _untrits(b[:, 32:48], 5), _untrits(b[:, 48:52], 4)], 1)
        return Grid(kind, b[:, 52:], d, d), q[:, None, :]
    if kind == "int3":
        s = b[:, 96:108]
        ls = _planes(s[:, :8], 4).reshape(-1, 16) | (_planes(s[:, 8:], 2).reshape(-1, 16) << 4)
        d = b[:, 108:].contiguous().view(torch.float16).float()
        scale = (d * (ls.float() - 32))[:, :, None]
        grid = Grid(kind, b[:, 96:], scale, 4 * scale)
        q = _planes(b[:, 32:96].reshape(-1, 32), 2).reshape(-1, 256)
        q |= _planes(b[:, :32], 1).reshape(-1, 256) << 2
    else:
        d = b[:, 80:].contiguous().view(torch.float16).float()
        scale, low = d[:, :1] * (b[:, :16] & 15), d[:, 1:] * (b[:, :16] >> 4)
        grid = Grid(kind, torch.cat([b[:, :16], b[:, 80:]], 1), scale[:, :, None], low[:, :, None])
        q = _planes(b[:, 16:80].reshape(-1, 32), 2)
    return grid, q.reshape(-1, 16, 16)


def _divide(a, b):
    return torch.where(b != 0, a / b, 0.)


def _half_bytes(x):
    if not torch.isfinite(x).all():
        raise ValueError("non-finite scale")
    return x.reshape(len(x), -1).to(torch.float16).contiguous().view(torch.uint8)


def fit(kind, weight, importance=None):
    """Fit one 256-column stripe. Round metadata to its storage precision before coding."""
    x = weight.float().reshape(-1, 256)
    imp = 1. if importance is None else importance.reshape(1, 256)
    if kind == "ternary":
        # Alternate nearest {-1,0,+1} and weighted least squares for the nonzero magnitude.
        a = x.abs()
        d = 1.5 * _divide((a * imp).sum(1, True), (torch.ones_like(a) * imp).sum(1, True))
        for _ in range(8):
            nz = (a > .5 * d) * imp
            d = _divide((a * nz).sum(1, True), nz.sum(1, True))
        d = d.half().float()[:, :, None]
        return Grid(kind, _half_bytes(d), d, d)

    w = x.reshape(-1, 16, 16)
    p = 1. if importance is None else imp.view(1, 16, 16)
    if kind == "int3":
        # Orient the extra signed level (-4) toward the larger extremum.
        peak = w.gather(2, w.abs().argmax(2, keepdim=True))
        step = peak / -4
        for _ in range(4):
            q = _divide(w, step).round().clamp(-4, 3)
            step = _divide((p * w * q).sum(2, True), (p * q.square()).sum(2, True))
        d = (step.gather(1, step.abs().argmax(1, keepdim=True)) / -32).half().float()
        ls = _divide(step, d).round().clamp(-32, 31)
        s = (ls + 32).byte()
        head = torch.cat([_join_bits((s & 15).view(-1, 2, 8), 4),
                          _join_bits((s >> 4).view(-1, 4, 4), 2), _half_bytes(d)], 1)
        return Grid(kind, head, d * ls, 4 * d * ls)

    if kind != "int2":
        raise ValueError(f"unknown format {kind}")
    low = -w.amin(2, True).clamp_max(0)
    step = (w.amax(2, True).clamp_min(0) + low) / 3
    # Fit an affine line through the four levels, constraining the intercept to be <= 0.
    mass = (torch.ones_like(w) * p).sum(2, True)
    mean_w = (p * w).sum(2, True) / mass
    for _ in range(4):
        q = _divide(w + low, step).round().clamp(0, 3)
        mean_q = (p * q).sum(2, True) / mass
        z = q - mean_q
        slope = _divide((p * z * (w - mean_w)).sum(2, True), (p * z.square()).sum(2, True))
        low = (slope * mean_q - mean_w).clamp_min(0)
        step = _divide((p * q * (w + low)).sum(2, True), (p * q.square()).sum(2, True)).clamp_min(0)
    d, m = [(t.amax(1, True) / 15).half().float() for t in (step, low)]
    ls, lm = [_divide(t, s).round().clamp(0, 15) for t, s in ((step, d), (low, m))]
    head = torch.cat([(ls.byte() | (lm.byte() << 4)).squeeze(2), _half_bytes(d), _half_bytes(m)], 1)
    return Grid(kind, head, d * ls, m * lm)


@torch.no_grad()
def quantize(kind, weight, H=None, damp=.01):
    """PTQ without calibration, or GPTQ with the unnormalized input Gram matrix H."""
    from .gptq import inverse_factor, round_stripe
    if kind not in FORMATS:
        raise ValueError(f"unknown format {kind}")
    rows, cols = weight.shape
    weight = weight.float()
    if rows == 0 or cols == 0 or cols % 256 or not torch.isfinite(weight).all():
        raise ValueError("expected finite rows of 256-weight blocks")
    if H is not None:
        if H.shape != (cols, cols) or H.device != weight.device:
            raise ValueError("Gram matrix must be square on the weight device")
        U = inverse_factor(H, damp)
        U = U / U.diagonal()[:, None]
        importance = H.diagonal().float().clamp_min(1e-12)
        weight = weight.clone()
    parts = []
    for a in range(0, cols, 256):
        w = weight[:, a:a + 256]
        grid = fit(kind, w, None if H is None else importance[a:a + 256])
        if H is None:
            codes = grid.position(w).round().clamp(0, LIMIT[kind])
        else:
            codes = round_stripe(weight, U, a, grid.scale[..., 0], grid.low[..., 0], LIMIT[kind])
        parts.append(grid.pack(codes, rows))
    return np.concatenate(parts, axis=1)
