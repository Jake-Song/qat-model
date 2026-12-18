"""Exact Q4_K block packing around ggml's own quantizer."""
import ctypes
from pathlib import Path

import numpy as np
import torch

Q4_K = 12
BLOCK = 144  # 256 weights: 2 FP16 scales, 12 bytes of 6-bit scales/mins, 128 bytes of codes


def ggml_quantize(lib, weight, importance=None, threads=8, kind=Q4_K, block=BLOCK):
    """Quantize [rows, cols] FP32 with ggml, weighted by per-column importance if given."""
    from concurrent.futures import ThreadPoolExecutor
    f = ctypes.CDLL(str(lib)).ggml_quantize_chunk
    ptr = ctypes.c_void_p
    f.argtypes = [ctypes.c_int, ptr, ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ptr]
    f.restype = ctypes.c_size_t
    x = np.ascontiguousarray(weight, dtype=np.float32)
    rows, cols = x.shape
    out = np.empty((rows, cols // 256 * block), dtype=np.uint8)
    imp = None if importance is None else np.ascontiguousarray(importance, dtype=np.float32)
    if imp is not None and (imp.shape != (cols,) or not (np.isfinite(imp).all() and imp.max() > 0)):
        raise ValueError("Bad importance")

    def run(span):
        a, b = span
        n = f(kind, x.ctypes.data, out.ctypes.data, a * cols, b - a, cols,
              imp.ctypes.data if imp is not None else None)
        if n != (b - a) * out.shape[1]:
            raise RuntimeError("ggml_quantize_chunk failed")

    f(kind, x.ctypes.data, out.ctypes.data, 0, 1, cols, imp.ctypes.data if imp is not None else None)
    step = max(1, rows // (threads * 4))
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, [(i, min(rows, i + step)) for i in range(0, rows, step)]))
    return out


def unpack(data):
    """Bytes [rows, n*144] -> d, dmin [N,1,1], ls, lm [N,8,1], codes [N,8,32]."""
    b = torch.from_numpy(np.ascontiguousarray(data)).reshape(-1, BLOCK)
    d = b[:, :4].contiguous().view(torch.float16).float()
    s = b[:, 4:16]
    ls = torch.cat([s[:, :4] & 63, (s[:, 8:12] & 15) | ((s[:, :4] >> 6) << 4)], 1)
    lm = torch.cat([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    q = b[:, 16:].reshape(-1, 4, 32)
    codes = torch.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32)
    return d[:, :1, None], d[:, 1:, None], ls[:, :, None], lm[:, :, None], codes


def pack(d, dmin, ls, lm, codes, rows):
    ls, lm, codes = (t.to("cpu", torch.uint8).reshape(len(t), 8, -1) for t in (ls, lm, codes))
    ls, lm = ls[:, :, 0], lm[:, :, 0]
    if max(ls.max(), lm.max()) > 63 or codes.max() > 15:
        raise ValueError("Q4_K field overflow")
    head = torch.cat([d, dmin], 1).reshape(-1, 2).to("cpu", torch.float16).contiguous().view(torch.uint8)
    scales = torch.cat([ls[:, :4] | ((ls[:, 4:] >> 4) << 6), lm[:, :4] | ((lm[:, 4:] >> 4) << 6),
                        (ls[:, 4:] & 15) | ((lm[:, 4:] & 15) << 4)], 1)
    q = codes.reshape(-1, 4, 2, 32)
    return torch.cat([head, scales, (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(-1, 128)], 1
                     ).reshape(rows, -1).numpy()


def decode(d, dmin, ls, lm, codes):
    return (d * ls) * codes - dmin * lm


def self_test(lib):
    import gguf
    x = np.random.default_rng(0).standard_normal((64, 2560), dtype=np.float32) * .02
    for imp in (None, np.random.default_rng(1).random(2560) + .01):
        data = ggml_quantize(lib, x, imp)
        fields = unpack(data)
        if not np.array_equal(pack(*fields, 64), data):
            raise ValueError("Q4_K round trip")
        ours = decode(*fields).reshape(64, -1).numpy()
        if not np.allclose(ours, gguf.dequantize(data, gguf.GGMLQuantizationType.Q4_K), atol=1e-7):
            raise ValueError("Q4_K decode")
    print("Q4_K pack/unpack matches ggml")


if __name__ == "__main__":
    import sys
    self_test(Path(sys.argv[1]))
