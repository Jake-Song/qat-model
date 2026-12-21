"""Custom ternary gradients against dense autograd. CPU only."""
import unittest

import numpy as np
import torch

from qat import bonsai, scale


def problem(rows, cols=256):
    torch.manual_seed(0)
    codes = torch.randint(0, 3, (rows, cols // 4, 4))
    packed = (codes << torch.arange(0, 8, 2)).sum(-1).byte()
    shifts = np.arange(0, 8, 2)
    lut = torch.from_numpy(((np.arange(256)[:, None] >> shifts) & 3).astype(np.float16) - 1).half()
    # Powers of two keep the FP16 products exact, so only the calculus is under test.
    s = 2. ** torch.randint(-4, 1, (rows, cols // 128)).float()
    return packed, lut, s.requires_grad_(), codes.view(rows, cols).float() - 1


class ScaleTest(unittest.TestCase):
    def check(self, fn, rows, shape):
        packed, lut, s, trits = problem(rows)
        x = (torch.randint(-8, 9, shape).float() / 8).requires_grad_()
        g = torch.randint(-8, 9, (*shape[:-1], rows)).float() / 8
        fn(x, s, packed, lut).backward(g)
        got = x.grad.clone(), s.grad.clone()
        x.grad = s.grad = None
        dense = (trits.view(rows, -1, 128) * s[..., None]).view(rows, -1)
        self.assertTrue(torch.equal(scale.weight(packed, s, lut).float(), dense))
        (x @ dense.T).backward(g)
        for a, b in zip(got, (x.grad, s.grad)):
            torch.testing.assert_close(a, b, rtol=3e-3, atol=3e-3)

    def test_linear(self):
        self.check(scale.TernaryLinear.apply, 32, (2, 5, 256))

    def test_head_slices(self):
        old, scale.Head.ROWS = scale.Head.ROWS, 7
        try:
            self.check(scale.Head.apply, 32, (6, 256))
        finally:
            scale.Head.ROWS = old

    def test_divergence(self):
        torch.manual_seed(1)
        t, z = torch.randn(4, 50), torch.randn(4, 50)
        want = (t.softmax(-1) * (t.softmax(-1) / z.softmax(-1)).log()).sum(-1)
        torch.testing.assert_close(scale.divergence(z, t), want)
        torch.testing.assert_close(scale.divergence(t + 3, t), torch.zeros(4), atol=1e-6, rtol=0)

    def test_positions_keep_answers(self):
        w = np.ones((2, 100), np.uint8)
        w[:, :10], w[0, 50], w[1, 60:64] = 0, 4, 4
        where = scale.positions(w, 0, 20)
        self.assertEqual(where.shape, (2, 20))
        self.assertTrue(50 in where[0] and set(range(60, 64)) <= set(where[1]) and where.min() >= 10)

    def test_unpack(self):
        raw = np.random.default_rng(0).integers(0, 256, (500, 28), np.uint8)
        np.testing.assert_array_equal(scale.unpack(torch.from_numpy(raw)).numpy(), bonsai.unpack_ptq1(raw))

    def test_ggml_group_order(self):
        x = torch.arange(4096.)
        grouped = x.unflatten(-1, (2, 16, 128)).transpose(-3, -2).flatten(-3)
        self.assertEqual(grouped[128].item(), 2048)  # head 1 is the second copy of key group 0
        self.assertEqual(grouped[256].item(), 128)


if __name__ == "__main__":
    unittest.main()
