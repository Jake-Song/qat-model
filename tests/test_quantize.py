"""Black-box GGUF tests for the native converter. Set BUILD to the CMake build directory."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import gguf
import numpy as np
from qbench.ssm_control import patch


BIN = Path(os.environ.get("BUILD", "build/cpu")) / "bin/qat-quantize"
Q8 = gguf.GGMLQuantizationType.Q8_0


def write_gguf(path, tensors, split=None):
    out = gguf.GGUFWriter(path, "llama")
    if split is not None:
        out.add_uint16("split.no", split)
        out.add_uint16("split.count", 2)
    for key, data in tensors.items():
        out.add_tensor(key, data, raw_dtype=Q8 if data.dtype == np.uint8 else None)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


class TestSSMControl(unittest.TestCase):
    def test_only_ssm_a_changes(self):
        with tempfile.TemporaryDirectory() as d:
            src, donor, output = [Path(d) / name for name in ("src", "donor", "output")]
            a = np.array([1., 2.], np.float32)
            b = np.array([1., 3.], np.float32)
            write_gguf(src, {"blk.0.ssm_a": a, "other": a})
            write_gguf(donor, {"blk.0.ssm_a": b, "other": b})
            self.assertEqual(patch(src, donor, output), {"blk.0.ssm_a": dict(changed=1, max_abs=1.)})
            tensors = gguf.GGUFReader(output).tensors
            np.testing.assert_array_equal(tensors[0].data, b)
            np.testing.assert_array_equal(tensors[1].data, a)
            with self.assertRaises(FileExistsError):
                patch(src, donor, src)


@unittest.skipUnless(BIN.is_file(), "run scripts/build.sh cpu and set BUILD to enable native tests")
class TestQuantize(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.ref = self.folder / "r0.gguf"
        self.base = self.folder / "r2.gguf"
        self.x = np.random.default_rng(44).normal(0, .01, (1024, 32)).astype(np.float32)
        self.x[:3] = 0
        self.x[1, :3] = [.056640625, .0283203125, -.0283203125]
        self.x[2, 0] = 1e-8  # subnormal scale rounds to zero
        self.x[3] = .25
        self.x[4] = -.125
        self.norm = np.arange(32, dtype=np.float32)
        self.q8 = gguf.quantize(self.x, Q8)
        write_gguf(self.ref, {"w": self.x, "norm": self.norm})
        write_gguf(self.base, {"norm": self.norm, "w": self.q8})

    def convert(self, mode, name, *, src=None, steps=16, threads=2, fail=False):
        output = self.folder / name
        p = subprocess.run([BIN, src or self.ref, self.base, output, mode, str(steps), str(threads)],
                           text=True, capture_output=True)
        if fail:
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(list(self.folder.glob("*.tmp.*")))
            return
        self.assertEqual(p.returncode, 0, p.stderr)
        return output, json.loads(p.stdout)

    def test_reference_and_rounding(self):
        ref, stats = self.convert("reference", "ref.gguf")
        self.assertEqual(ref.read_bytes(), self.base.read_bytes())
        self.assertEqual(stats["changed_codes"], 0)
        out, stats = self.convert("fp16", "fp16.gguf")
        self.assertEqual(stats["changed_scales"], 0)
        blob = gguf.GGUFReader(out).tensors[1]
        self.assertEqual(blob.data[1, 3:5].view(np.int8).tolist(), [63, -63])
        self.assertEqual(self.q8[1, 3:5].view(np.int8).tolist(), [64, -64])
        for index in (0, 2):
            np.testing.assert_array_equal(blob.data[index], self.q8[index])
        np.testing.assert_array_equal(blob.data[:, :2], self.q8[:, :2])

    def test_tiny_reciprocal_overflow(self):
        # A real Qwen3.5 BF16 attention block with subnormal FP32 scale.
        tiny = np.full((1, 32), np.finfo(np.float32).tiny * 10, np.float32)
        tiny[:, ::2] *= -1
        write_gguf(self.ref, {"w": tiny})
        raw = np.zeros((1, 34), np.uint8)
        write_gguf(self.base, {"w": raw})
        for method in ("reference", "fp16", "mse"):
            out, _ = self.convert(method, method + ".gguf")
            self.assertEqual(out.read_bytes(), self.base.read_bytes())
        raw[0, 2] = 1
        write_gguf(self.base, {"w": raw})
        self.convert("fp16", "bad.gguf", fail=True)

    def test_block_errors_and_non_q8_bytes(self):
        def sse(blob):
            decoded = gguf.dequantize(blob, Q8)
            return np.sum((self.x.astype(np.float64) - decoded)**2, axis=1)

        original = sse(self.q8)
        fp16, _ = self.convert("fp16", "fp16.gguf")
        rounded = sse(gguf.GGUFReader(fp16).tensors[1].data)
        self.assertTrue((rounded <= original).all())
        for steps in (16, 64, 256):
            path, stats = self.convert("mse", f"mse{steps}.gguf", steps=steps)
            blob = gguf.GGUFReader(path).tensors[1]
            before, after = self.base.read_bytes(), path.read_bytes()
            self.assertEqual(len(before), len(after))
            self.assertEqual(before[:blob.data_offset], after[:blob.data_offset])
            end = blob.data_offset + blob.n_bytes
            self.assertEqual(before[end:], after[end:])
            new = sse(blob.data)
            self.assertTrue((new <= rounded).all())
            self.assertLess(new.sum(), rounded.sum())
            self.assertAlmostEqual(new.sum() / self.x.size, stats["candidate_mse"], places=15)
            self.assertEqual(stats["changed_codes"], np.count_nonzero(blob.data[:, 2:] != self.q8[:, 2:]))
            self.assertEqual(stats["improved_blocks"], np.count_nonzero(new < original))

    def test_shards_and_thread_determinism(self):
        first = self.folder / "x-00001-of-00002.gguf"
        write_gguf(first, {"norm": self.norm}, split=0)
        write_gguf(self.folder / "x-00002-of-00002.gguf", {"w": self.x}, split=1)
        a, _ = self.convert("mse", "one.gguf", threads=1)
        b, _ = self.convert("mse", "many.gguf", src=first)
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_fail_closed(self):
        original = self.base.read_bytes()
        self.convert("fp16", self.base.name, fail=True)
        self.assertEqual(self.base.read_bytes(), original)
        for bad in (self.x[:10], self.x + 1, np.full_like(self.x, np.nan)):
            broken = self.folder / "bad.gguf"
            write_gguf(broken, {"norm": self.norm, "w": bad})
            self.convert("mse", "failed.gguf", src=broken, fail=True)
            self.assertFalse((self.folder / "failed.gguf").exists())
        self.base.write_bytes(original[:-100])
        self.convert("reference", "failed.gguf", fail=True)
        self.assertFalse((self.folder / "failed.gguf").exists())
