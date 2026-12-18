from pathlib import Path
import os
import unittest

import numpy as np

try:
    import torch
    from qat import model, q4k
except ImportError:
    torch = None
from qat import compare


class CompareTest(unittest.TestCase):
    def test_chunk_kl(self):
        line = "{:4d}   6.0 ±  0.5   0.01 ±  0.002   {:.5f} ±  0.002   92.0 ±  1.0 %   97.0 ±  0.9 %\n"
        values = compare.chunk_kl(line.format(1, .04) + line.format(2, .03))
        np.testing.assert_allclose(values, [.04, .02])
        with self.assertRaises(ValueError):
            compare.chunk_kl("nothing")


@unittest.skipIf(torch is None, "QAT environment not installed")
class QatTest(unittest.TestCase):
    def test_q4k_bytes(self):
        lib = Path(os.environ.get("BUILD", "build")) / "bin/libggml-base.so"
        q4k.self_test(lib)

    def test_delta_scan_matches_recurrence(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(3, 20, 128, dtype=torch.float64) for _ in range(3))
        k = torch.nn.functional.normalize(k, dim=-1)
        log_decay, beta = -torch.rand(3, 20).double(), torch.rand(3, 20).double()
        state, out = torch.zeros(3, 128, 128).double(), []
        for t in range(20):
            state = state * log_decay[:, t, None, None].exp()
            delta = (v[:, t] - (state @ k[:, t, :, None])[..., 0]) * beta[:, t, None]
            state = state + delta[..., None] * k[:, t, None]
            out.append((state @ q[:, t, :, None])[..., 0])
        torch.testing.assert_close(model.delta_scan(q, k, v, log_decay, beta), torch.stack(out, 1))
