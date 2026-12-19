"""Small, CPU-only fixtures for the Bonsai weight comparisons."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gguf
import numpy as np

from qat import bonsai, bonsai_bench


class ThinkingTest(unittest.TestCase):
    def test_score_only_after_final_marker(self):
        rows = [dict(task="test", id=str(i), answer="A", mode="choice",
                     prompt="A. First\nB. Second\n<think>\n\n</think>\n\n") for i in range(16)]
        frozen = {row["id"]: [10, 11, 12] for row in rows}
        endings = iter(([7, 11, 8], [8, 8, 8, 8]) * 8)

        def response(port, endpoint, data):
            if endpoint == "/tokenize":
                ids = {"</think>": [11], rows[0]["prompt"]: [10, 11, 12]}.get(data["content"], [10])
                obj = dict(tokens=ids)
            elif endpoint == "/completion":
                n = len(data["prompt"])
                ids = next(endings) if n == 1 else [8]
                obj = dict(tokens=ids, timings=dict(cache_n=0, prompt_n=n, predicted_n=len(ids),
                                                     prompt_ms=5, predicted_ms=len(ids)))
            else:
                self.assertEqual(endpoint, "/detokenize")
                self.assertEqual(data["tokens"], [8])
                obj = dict(content="A")
            return nullcontext(StringIO(json.dumps(obj)))

        with TemporaryDirectory() as tmp, patch.object(bonsai_bench.server, "post", response), redirect_stdout(StringIO()):
            scores = bonsai_bench.thinking_pairs(1, rows, frozen, Path(tmp), limit=4)
            answers = [json.loads(line) for line in (Path(tmp) / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual(len(answers), 32)
        self.assertEqual(scores["off"]["correct"], 16)
        self.assertEqual(scores["on"]["correct"], 8)
        self.assertEqual(scores["on"]["limit_hit"], 8)
        self.assertEqual(sum(not a["finished"] for a in answers), 8)


class BonsaiTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(33)

    def test_compact_layout(self):
        # Each byte holds five base-3 digits, the last two have one padding trit.
        trits = self.rng.integers(3, size=(400, 128), dtype=np.uint8)
        trits[:3] = np.arange(3)[:, None]
        parts = []
        for start, width, count in ((0, 16, 5), (80, 8, 5), (120, 2, 4)):
            code = np.zeros((len(trits), width), dtype=int)
            for i in range(count):
                code += trits[:, start+i*width:start+(i+1)*width].astype(int) * 3**(4-i)
            parts.append(((code * 256 + 242) // 243).astype(np.uint8))
        raw = np.column_stack([*parts, self.rng.integers(256, size=(len(trits), 2), dtype=np.uint8)])
        np.testing.assert_array_equal(bonsai.unpack_ptq1(raw), trits)
        q2 = np.zeros((len(raw), 2, 18), dtype=np.uint8)
        q2[:, :, :2] = raw[:, None, 26:]
        for i in range(4):
            q2[:, :, 2:] |= trits[:, i::4].reshape(len(raw), 2, 16) << (2*i)
        pq2 = np.column_stack([raw[:, 26:], q2[:, :, 2:].reshape(len(raw), 32)])
        self.assertTrue(bonsai.check_blocks(q2, raw, 143))
        self.assertTrue(bonsai.check_blocks(q2, pq2, 142))
        q2[9, 1, 0] ^= 1
        self.assertFalse(bonsai.check_blocks(q2, raw, 143))
        self.assertFalse(bonsai.check_blocks(q2, pq2, 142))
        q2[9, 1, 0] ^= 1
        q2[35, 1, -1] ^= 64
        self.assertFalse(bonsai.check_blocks(q2, raw, 143))
        self.assertFalse(bonsai.check_blocks(q2, pq2, 142))

    def test_repack_roundtrip(self):
        x = self.rng.standard_normal((9, 512), dtype=np.float32)
        x[0] = 0
        x[1, :64] = 0
        tq = gguf.quantize(x, bonsai.TQ)
        q2 = bonsai.repack(tq)
        np.testing.assert_array_equal(gguf.dequantize(tq, bonsai.TQ), gguf.dequantize(q2, bonsai.Q2))
        with TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "tq.gguf", Path(tmp) / "q2.gguf"
            writer = gguf.GGUFWriter(source, "qwen35")
            writer.add_name("test")
            writer.add_tensor("matrix", tq, raw_dtype=bonsai.TQ)
            writer.add_tensor("other", x[2])
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            bonsai.repack_model(source, dest)
            result = gguf.GGUFReader(dest)
            self.assertEqual(result.tensors[0].tensor_type, bonsai.Q2)
            np.testing.assert_array_equal(result.tensors[0].data, q2)
            np.testing.assert_array_equal(result.tensors[1].data, x[2])
            with self.assertRaises(FileExistsError):
                bonsai.repack_model(source, dest)

    def test_group_checks(self):
        x = self.rng.choice([-1., 1.], size=(2, 128)).astype(np.float32)
        x[:, ::4] = 0
        data = gguf.quantize(x, bonsai.Q2)
        values, scales = bonsai.decode_groups(data)
        np.testing.assert_array_equal(values, x)
        np.testing.assert_array_equal(scales, np.ones((2, 1)))
        broken = data.copy()
        broken[0, 18] ^= 1
        with self.assertRaisesRegex(ValueError, "different scales"):
            bonsai.decode_groups(broken)
        data[1, 2] |= 3
        with self.assertRaisesRegex(ValueError, "ternary values"):
            bonsai.decode_groups(data)

    def test_rotate_and_gdn_head_order(self):
        h = bonsai.hadamard(512)
        with self.assertRaises(ValueError):
            bonsai.hadamard(3)
        for width, gdn in ((2560, False), (4096, True)):
            w = self.rng.standard_normal((3, width), dtype=np.float32)
            x = self.rng.standard_normal(width, dtype=np.float32)
            signs = self.rng.choice([-1., 1.], size=width).astype(np.float32)
            target = w @ x
            if gdn:
                heads = x.reshape(32, 128)
                x = np.concatenate([heads[i + repeat*16] for i in range(16) for repeat in range(2)])
            # Compute the activation transform independently using butterfly additions.
            z = x * signs
            stride = 1
            while stride < 512:
                a, b = z.reshape(-1, 2, stride).transpose(1, 0, 2)
                z = np.stack([a+b, a-b], axis=1).reshape(-1)
                stride *= 2
            rotated = bonsai.rotate_weight(w, signs, h, gdn)
            np.testing.assert_allclose(rotated @ (z / np.sqrt(512)), target, atol=2e-4)

    def test_cap_and_swaps(self):
        x = self.rng.standard_normal((50, 128), dtype=np.float32)
        ptq, fitted = bonsai.fit(x)
        y = np.sign(x) * np.float32(.75)
        scale = np.full((len(x), 1), .75, dtype=np.float32)
        outputs, extra = bonsai.swaps(x, y, scale)
        self.assertGreater(np.max((ptq == 0).sum(1)), 42)
        for name in ("capped", "recode"):
            self.assertTrue(((outputs[name] == 0).sum(1) <= 42).all())
        np.testing.assert_array_equal(np.sign(outputs["refit"]), np.sign(y))
        np.testing.assert_array_equal(np.abs(outputs["refit"][:, 0]), np.abs(x).mean(1).astype(np.float16))
        np.testing.assert_array_equal(np.abs(outputs["recode"]).max(1), scale[:, 0])
        stats = bonsai.measure(x, y, scale, ptq, fitted, x)
        stats.update(extra)
        summary = bonsai.summarize(stats)
        self.assertAlmostEqual(summary["nrmse"], np.linalg.norm(x-y) / np.linalg.norm(x), places=6)
        self.assertAlmostEqual(summary["capped"]["zero_frac"], np.mean(outputs["capped"] == 0))
        self.assertAlmostEqual(summary["ls"]["code_match"], np.mean(np.sign(y) == np.sign(ptq)))

    def test_refit_preserves_codes_for_negative_dot(self):
        x = np.ones((1, 128), dtype=np.float32)
        outputs, extra = bonsai.swaps(x, -x, np.ones((1, 1), dtype=np.float32))
        self.assertEqual(extra["refit_clipped"], 1)
        encoded = gguf.quantize(outputs["refit"], bonsai.Q2)
        decoded, scales = bonsai.decode_groups(encoded)
        np.testing.assert_array_equal(np.sign(decoded), -x)
        self.assertEqual(scales.item(), np.finfo(np.float16).smallest_subnormal)

    def test_projection_families(self):
        self.assertEqual(bonsai.family("token_embd.weight"), "embedding")
        self.assertEqual(bonsai.family("blk.1.attn_gate.weight"), "gdn")
        self.assertEqual(bonsai.family("blk.1.attn_qkv.weight"), "gdn")
        self.assertEqual(bonsai.family("blk.1.ssm_out.weight"), "gdn")
        self.assertEqual(bonsai.family("blk.3.attn_q.weight"), "attention")
        self.assertEqual(bonsai.family("blk.3.ffn_gate.weight"), "ffn")
        with self.assertRaises(ValueError):
            bonsai.family("blk.3.attn_norm.weight")


if __name__ == "__main__":
    unittest.main()
