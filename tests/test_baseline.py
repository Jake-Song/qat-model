import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import gguf
import numpy as np

from qbench import gates, metrics, server, weights
from qbench.__main__ import check_offload, load_tasks


def tensor(data, dtype):
    raw = np.asarray(data)
    count = raw.size if dtype == "F32" else raw.size // 34 * 32
    return SimpleNamespace(data=raw, tensor_type=gguf.GGMLQuantizationType[dtype],
                           shape=np.array([count]), n_elements=count)


def block(scale, code):
    raw = np.frombuffer(struct.pack("<e", scale) + bytes([code]) * 32, np.uint8)
    return tensor(raw.reshape(1, 34), "Q8_0")


class TestBaseline(unittest.TestCase):
    def test_paired_scores(self):
        a = [dict(id=i, task="a", correct=(i == 0)) for i in range(2)]
        b = [dict(id=i, task="a", correct=(i == 1)) for i in range(2)]
        self.assertEqual(metrics.task_deltas(a, b)["a"],
                         dict(n=2, lost=1, gained=1, delta_pp=0))
        with self.assertRaises(ValueError):
            metrics.task_deltas(a, b[::-1])

    def test_paired_interval(self):
        rng = np.random.default_rng(42)
        self.assertIsNone(gates.task_interval(dict(n=20, lost=0, gained=0), rng))
        low, high = gates.task_interval(dict(n=20, lost=1, gained=1), rng)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_trailing_singleton(self):
        self.assertEqual(weights.ggml_shape([2048]), weights.ggml_shape([2048, 1]))
        self.assertNotEqual(weights.ggml_shape([2048]), weights.ggml_shape([1, 2048]))
        ref = tensor(np.ones((1, 2048), np.float32), "F32")
        ref.shape = np.array([2048, 1])
        dst = tensor(np.ones(2048, np.float32), "F32")
        self.assertEqual(weights.weight_errors({"a": ref}, {"a": dst})["aligned"]["mse"], 0)

    def test_element_weighted(self):
        ref = dict(x=tensor(np.ones((1, 32), np.float32), "F32"),
                   y=tensor(np.zeros(8, np.float32), "F32"))
        dest = dict(x=block(.5, 255), y=ref["y"])
        stats = weights.weight_errors(ref, dest)
        self.assertEqual(stats, weights.weight_errors(ref, dest, threads=2))
        self.assertAlmostEqual(stats["q8"]["mse"], 2.25)
        self.assertAlmostEqual(stats["aligned"]["mse"], 72/40)
        self.assertAlmostEqual(stats["aligned"]["nrmse"], 1.5)

    def test_bytes(self):
        x = {"a": block(1, 0)}
        self.assertEqual(weights.bit_match(x, {"a": block(.5, 0)})["scale_match"], 0)
        self.assertEqual(weights.bit_match(x, {"a": block(.5, 0)})["code_match"], 1)
        self.assertEqual(weights.bit_match(x, {"a": block(1, 255)})["code_match"], 0)

    def test_compatibility(self):
        meta = dict(architecture="qwen35moe", tokenizer="a", width=1, layers=1,
                    vocab=8, tensors={"a": dict(shape=[2])})
        for mismatch in [dict(tokenizer="b"), dict(tensors={"a": dict(shape=[1])})]:
            with self.assertRaises(ValueError):
                weights.check_compatible(meta, meta | mismatch)
        unpadded = meta | dict(unpadded_tokenizer="common")
        weights.check_compatible(unpadded, unpadded | dict(tokenizer="b", padding_token_id=55))
        with self.assertRaises(ValueError):
            weights.check_compatible(unpadded, unpadded | dict(tokenizer="b", unpadded_tokenizer="x"))

    def test_router(self):
        ref = np.array([[0, 1, 2, 3]])
        self.assertEqual(metrics.router_overlap(ref, np.array([[3, 1, 0, 7]])), .75)
        with self.assertRaises(ValueError):
            metrics.router_overlap(ref, np.array([[3, 1, 1, 0]]))

    def test_parsing(self):
        log = """Mean PPL(Q) : 2.10 ± 0.5
Mean PPL(base) : 2 ± 0.4
Mean PPL(Q)/PPL(base) : 1.05
Mean    KLD: 0.0100
99.9%   KLD: 0.03
Same top p: 94.01 ± 1 %"""
        out = metrics.parse_kl(log)
        self.assertEqual(out["p999_kld"], .03)
        self.assertEqual(out["top1_pct"], 94.01)
        for bad in ("", log.replace("2.10", "nan"), log + log):
            with self.assertRaises(ValueError):
                metrics.parse_kl(bad)

    def test_kld_header(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "kld"
            size = metrics.kld_size(4, 1, 3)
            self.assertEqual(size, 20 + 16 + 16)
            path.write_bytes(struct.pack("<8siii", b"_logits_", 4, 3, 1) + bytes(size - 20))
            self.assertEqual(len(metrics.read_ids(path, 4, 1, 3)), 4)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                metrics.read_ids(path, 4, 1, 3)

    def test_grading(self):
        self.assertTrue(server.correct(dict(mode="choice", answer="C"), "(C) Paris"))
        self.assertFalse(server.correct(dict(mode="choice", answer="A"), "Another choice"))
        self.assertTrue(server.correct(dict(mode="number", answer="-1200"), "3 steps. -1,200"))
        self.assertFalse(server.correct(dict(mode="exact", answer="no"), "not sure"))
        with TemporaryDirectory() as d:
            p = Path(d) / "tasks.jsonl"
            row = dict(id=1, mode="exact", task="test", answer="one", prompt="?", max_tokens=2)
            p.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                load_tasks(p)

    def test_offload_and_noise(self):
        with TemporaryDirectory() as d:
            log = Path(d) / "gpu.log"
            for text in ("", "offloaded 5/41 layers to GPU"):
                log.write_text(text)
                with self.assertRaises(ValueError):
                    check_offload(log)
            log.write_text("offloaded 41/41 layers to GPU")
            check_offload(log)
        row = dict(prefill_tps=1, decode_tps=1, e2e_output_tps=1, e2e_ms=1, first_content_ms=1)
        self.assertFalse(metrics.summarize([row, row])["repeat_recommended"])
        self.assertTrue(metrics.summarize([row, row | dict(decode_tps=2)])["repeat_recommended"])
