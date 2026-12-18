"""Cross-check GGUF bytes, training and export without a GPU or a downloaded model."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gguf
import numpy as np

from qat import benchmark

try:
    import torch
except ImportError:
    torch = None
else:
    from qat import lowbit, q4k
    from qat.convert import convert
    from qat.train import FakeQuant, init_embedding


class BenchmarkTest(unittest.TestCase):
    def test_decode_to_eos(self):
        tokens = ["ĠB", "<|im_end|>", "A"]
        self.assertEqual(benchmark.decode([0, 1, 2], tokens, {1}), " B")

    def test_option_range(self):
        row = {"prompt": "Question\nA. One\nB. Two\n"}
        self.assertTrue(benchmark.valid_choice(row, " (A)"))
        self.assertFalse(benchmark.valid_choice(row, "O"))
        self.assertFalse(benchmark.valid_choice(row, "Apple"))

    def test_speed_repeats(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(models={"m": Path("input")}, out=Path(tmp),
                                   kld="teacher", prompt=128, generate=256, repeats=3, warmups=1)
            row = dict(prompt_tokens=128, generated=256, device_buffer_bytes=500, decode_p99_ms=10.)
            samples = [json.dumps(dict(row, decode_tok_s=t)) for t in (200, 90, 100, 110)]
            with patch("qat.benchmark.run", return_value="\n".join(samples)):
                result = benchmark.speed(args)["m"]
                self.assertEqual(result["mean_tok_s"], 100)
                self.assertEqual(result["cv_pct"], 10)
            with patch("qat.benchmark.run", return_value=samples[0]), self.assertRaises(ValueError):
                benchmark.speed(args)


@unittest.skipIf(torch is None, "requires the QAT environment")
class LowbitTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.w = .02 * torch.randn(24, 512)
        self.w[:4] = torch.tensor([0., .125, -.125, 1e-10])[:, None]

    def check_decode(self, kind, data):
        grid, codes = lowbit.unpack(kind, data)
        np.testing.assert_array_equal(grid.pack(codes, len(data)), data)
        ref = gguf.dequantize(data, gguf.GGMLQuantizationType[lowbit.FORMATS[kind]])
        decoded = (grid.scale * codes - grid.low).reshape(ref.shape).numpy()
        np.testing.assert_array_equal(decoded, ref)
        return torch.from_numpy(ref)

    def test_training_rows(self):
        ids = np.array([[2, 7, 7], [9, 0, 12]], np.int32)
        dest = np.empty((*ids.shape, self.w.shape[1]), np.float16)
        for t in (gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.TQ1_0):
            data = gguf.quantize(self.w.numpy(), t)
            init_embedding(dest, ids, data, t)
            np.testing.assert_array_equal(dest, gguf.dequantize(data, t)[ids].astype(np.float16))

    def test_ptq(self):
        for kind, limit in zip(("int3", "int2", "ternary"), (.18, .32, .49)):
            with self.subTest(kind=kind):
                data = lowbit.quantize(kind, self.w)
                y = self.check_decode(kind, data)
                self.assertTrue((y[0] == 0).all())
                self.assertLess((y[1:3] - self.w[1:3]).abs().max(), .0002)
                self.assertLess((y[4:] - self.w[4:]).norm() / self.w[4:].norm(), limit)

    def test_ggml_bytes(self):
        lib = Path(os.environ.get("BUILD", "build")) / "bin/libggml-base.so"
        if not lib.is_file():
            self.skipTest("set BUILD for ggml reference test")
        for kind, name in lowbit.FORMATS.items():
            with self.subTest(kind=kind):
                data = q4k.ggml_quantize(lib, self.w.numpy(), kind=gguf.GGMLQuantizationType[name],
                                         block=lowbit.block_bytes(kind))
                self.check_decode(kind, data)

    def test_gptq_ste(self):
        x = torch.randn(1024, 512)
        H = x.T @ x
        for kind in lowbit.FORMATS:
            with self.subTest(kind=kind):
                saved = self.w.clone()
                data = lowbit.quantize(kind, self.w, H)
                torch.testing.assert_close(self.w, saved)
                expected = self.check_decode(kind, data)
                layer = FakeQuant(data, self.w, kind)
                torch.testing.assert_close(layer(), expected, rtol=0, atol=0)
                np.testing.assert_array_equal(layer.export(), data)
                layer().sum().backward()
                torch.testing.assert_close(layer.latent.grad, layer.scale.expand_as(layer.latent))
                with torch.no_grad():
                    layer.latent.add_(1.)
                self.assertFalse(np.array_equal(layer.export(), data))
                torch.testing.assert_close(layer(), self.check_decode(kind, layer.export()), rtol=0, atol=0)

    def test_invalid(self):
        for kind in lowbit.FORMATS:
            with self.assertRaises(ValueError):
                lowbit.quantize(kind, self.w, torch.eye(10))
            with self.assertRaises(ValueError):
                lowbit.quantize(kind, self.w[:, :-1])
            grid, codes = lowbit.unpack(kind, lowbit.quantize(kind, self.w))
            codes[0, 0, 0] = lowbit.LIMIT[kind] + 1
            with self.assertRaises(ValueError):
                grid.pack(codes, len(self.w))

    def test_convert(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, teacher = root / "base.gguf", root / "bf16.gguf"
            names = [f"blk.0.ffn_{part}.weight" for part in ("gate", "up", "down")]
            for file in (base, teacher):
                writer = gguf.GGUFWriter(file, "qwen35")
                writer.add_block_count(1)
                writer.add_token_list(["a", "b"])
                writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
                writer.add_tensor("norm", np.arange(8, dtype=np.float32))
                for name in [*names, "token_embd.weight"]:
                    data = gguf.quantize(self.w.numpy(), gguf.GGMLQuantizationType.BF16)
                    writer.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.BF16)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()

            for kind in lowbit.FORMATS:
                out, trained = root / kind, root / (kind + "-trained")
                convert(base, out, kind, teacher=teacher)
                reader = gguf.GGUFReader(out)
                self.assertEqual(reader.get_field("tokenizer.ggml.tokens").contents(), ["a", "b"])
                tensors = {t.name: t for t in reader.tensors}
                np.testing.assert_array_equal(tensors["norm"].data, np.arange(8))
                self.assertEqual(tensors["token_embd.weight"].tensor_type.name, "BF16")
                full = root / (kind + "-all")
                convert(teacher, full, kind, teacher=teacher, scope="all")
                other = {t.name: t for t in gguf.GGUFReader(full).tensors}
                self.assertEqual(other["token_embd.weight"].tensor_type.name, lowbit.FORMATS[kind])
                for name in names:
                    np.testing.assert_array_equal(tensors[name].data, other[name].data)
                (root / "format.txt").write_text(kind)
                for name in names:
                    self.assertEqual(tensors[name].tensor_type.name, lowbit.FORMATS[kind])
                    self.assertEqual(tensors[name].shape.tolist(), [512, 24])
                    np.save(root / (name + ".npy"), tensors[name].data)
                convert(base, trained, kind, trained=root)
                self.assertEqual(out.read_bytes(), trained.read_bytes())
                with self.assertRaises(FileExistsError):
                    convert(base, out, kind, teacher=teacher)
                np.save(root / (names[-1] + ".npy"), np.zeros((2, 3), np.uint8))
                with self.assertRaises(ValueError):
                    convert(base, root / "bad", kind, trained=root)
                self.assertFalse((root / "bad").exists())
