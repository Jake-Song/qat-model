"""GPTQ error feedback on the exact Q4_K grid, one 256-column super-block at a time."""
import torch

from . import q4k


def inverse_factor(H, damp=.01):
    H = H.double()
    H = H + torch.eye(len(H), device=H.device, dtype=H.dtype) * damp * H.diagonal().mean()
    inv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    return torch.linalg.cholesky(inv, upper=True).float()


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
            codes = torch.zeros(n, 256, device=H.device)
            error = torch.zeros(n, 256, device=H.device)
            for j in range(256):
                s, m, w = scale[:, j // 32], low[:, j // 32], W[:, a + j]
                q = torch.where(s != 0, (w + m) / s, 0).round().clamp(0, 15)
                codes[:, j] = q
                error[:, j] = w - (s * q - m)
                if j < 255:
                    W[:, a+j+1:a+256] -= error[:, j, None] * U[a + j, a+j+1:a+256]
            if a + 256 < cols:
                W[:, a+256:] -= error @ U[a:a+256, a+256:]
            parts.append(torch.from_numpy(q4k.pack(d, dmin, ls, lm, codes.view(n, 8, 32), n)))
        out.append(torch.cat(parts, 1))
    return torch.cat(out).numpy()
