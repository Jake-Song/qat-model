"""GPTQ error feedback on a fixed quantization grid, one 256-column super-block at a time."""
import torch

from . import q4k


def inverse_factor(H, damp=.01):
    H = H.double()
    H = H + torch.eye(len(H), device=H.device, dtype=H.dtype) * damp * H.diagonal().mean()
    inv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    return torch.linalg.cholesky(inv, upper=True).float()


def round_stripe(weight, U, start, scale, low, limit):
    """Compensate later columns in place. U is normalized to a unit diagonal."""
    w = weight[:, start:start+256]
    codes, error = torch.empty_like(w), torch.empty_like(w)
    group = 256 // scale.shape[1]
    for j in range(256):
        s, m = scale[:, j // group], low[:, j // group]
        q = torch.where(s != 0, (w[:, j] + m) / s, 0.).round().clamp(0, limit)
        codes[:, j] = q
        error[:, j] = w[:, j] - (s * q - m)
        if j < 255:
            w[:, j+1:] -= error[:, j, None] * U[start + j, start+j+1:start+256]
    if start + 256 < weight.shape[1]:
        weight[:, start+256:] -= error @ U[start:start+256, start+256:]
    return codes


def quantize(lib, weight, H, damp=.01, chunk=32768):
    """weight [rows, cols] on any device, H = E[x x^T] on GPU. Returns Q4_K bytes."""
    U = inverse_factor(H, damp)
    U = U / U.diagonal()[:, None]
    importance = H.diagonal().float().clamp_min(1e-12).cpu().numpy()
    rows, cols = weight.shape
    out = []
    for r in range(0, rows, chunk):
        W = weight[r:r + chunk].to(H.device, torch.float32).clone()
        n = len(W)
        parts = []
        for a in range(0, cols, 256):
            # ggml picks scales and mins for the already-compensated weights.
            data = q4k.ggml_quantize(lib, W[:, a:a+256].cpu().numpy(), importance[a:a+256])
            d, dmin, ls, lm, _ = (t.to(H.device) for t in q4k.unpack(data))
            scale, low = (d * ls)[:, :, 0], (dmin * lm)[:, :, 0]
            codes = round_stripe(W, U, a, scale, low, 15)
            parts.append(torch.from_numpy(q4k.pack(d, dmin, ls, lm, codes.view(n, 8, 32), n)))
        out.append(torch.cat(parts, 1))
    return torch.cat(out).numpy()
