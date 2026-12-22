"""CPU checks for the one-row PTQ1_0 edit."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from qat import think_edit


def block(scale):
    return bytes(range(26)) + struct.pack("<e", scale)


class ThinkEditTest(unittest.TestCase):
    def test_individual_groups(self):
        row = block(1) + block(2)
        self.assertEqual(think_edit.rescale(row, [1.25, 0.5]), block(1.25) + block(1))
        self.assertEqual(think_edit.rescale(row, [1.6, 1.6]), think_edit.rescale(row, 1.6))
        for gains in ([], [1], [1, 2, 3], [[1, 2]], [0, 1], [1, float("nan")]):
            with self.subTest(gains=gains), self.assertRaises(ValueError):
                think_edit.rescale(row, gains)

    def test_rescale_checks_range_after_rounding(self):
        self.assertEqual(think_edit.rescale(block(1) + block(2), 1.5), block(1.5) + block(3))
        for gain in (0, -1, float("inf"), float("nan"), 1e-15, 65536):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                think_edit.rescale(block(1), gain)

    def test_only_close_row_changes(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(think_edit, "PrismHeader") as header:
            source, output = (Path(folder) / f"{n}.gguf" for n in ("base", "edit"))
            original = b"meta" + block(1) + block(2) + block(3) + b"more"
            source.write_bytes(original)
            r = header.return_value
            r.data = memoryview(original)
            r.entries = {"token_embd.weight": ([128, 3], 143, 4)}
            r.get_field.return_value.contents.side_effect = [True, ["a", "</think>", "b"]]
            info = think_edit.edit(source, output, 1.5)
            self.assertEqual(info["start"], 32)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), b"meta" + block(1) + block(3) + block(3) + b"more")
            for path in (output, source):
                with self.assertRaises(FileExistsError):
                    think_edit.edit(source, path, 1.5)

    def test_bad_model_is_rejected_before_publishing(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(think_edit, "PrismHeader") as header:
            out = Path(folder) / "output.gguf"
            r = header.return_value
            r.entries = {"token_embd.weight": ([128, 2], 143, 4)}
            r.get_field.return_value.contents.side_effect = [True, ["a", "b"]]
            with self.assertRaises(ValueError):
                think_edit.edit(Path("unused"), out, 1.5)
            self.assertFalse(out.exists())
