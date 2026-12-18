"""Quantize Qwen3.5 BF16 matrices or export low-bit FFNs from qat.train."""
import argparse
import os
from pathlib import Path
import tempfile

import gguf
import numpy as np
import torch

from . import lowbit

FILE_TYPES = {"int3": gguf.LlamaFileType.MOSTLY_Q3_K_S, "int2": gguf.LlamaFileType.MOSTLY_Q2_K,
              "ternary": gguf.LlamaFileType.MOSTLY_TQ1_0}


def convert(base, out, kind, *, teacher=None, trained=None, device="cpu", scope="ffn"):
    if out.exists():
        raise FileExistsError(out)
    if (teacher is None) == (trained is None):
        raise ValueError("provide exactly one of teacher or trained")
    reader = gguf.GGUFReader(base)
    if reader.get_field("general.architecture").contents() != "qwen35":
        raise ValueError("expected a qwen35 base")
    layers = reader.get_field("qwen35.block_count").contents()
    names = {f"blk.{i}.ffn_{part}.weight" for i in range(layers) for part in ("gate", "up", "down")}
    if not names.issubset(t.name for t in reader.tensors):
        raise ValueError("missing FFN weights")
    if scope not in ("ffn", "all") or (scope == "all" and trained is not None):
        raise ValueError("all-matrix conversion requires a BF16 teacher")
    if teacher is not None:
        source = reader if teacher == base else gguf.GGUFReader(teacher)
        src = {t.name: t for t in source.tensors}
        if scope == "all":
            if {t.name for t in reader.tensors} != src.keys():
                raise ValueError("base and teacher tensor names differ")
            names.update(t.name for t in source.tensors if t.tensor_type.name == "BF16")
    if trained is not None and (trained / "format.txt").read_text().strip() != kind:
        raise ValueError("training format mismatch")
    dtype = gguf.GGMLQuantizationType[lowbit.FORMATS[kind]]

    def shape(t):
        cols, rows = map(int, t.shape)
        if cols % 256:
            raise ValueError(f"unaligned {t.name}")
        return rows, cols // 256 * lowbit.block_bytes(kind)

    def replacement(t):
        if teacher is not None:
            ref = src[t.name]
            if ref.tensor_type.name != "BF16" or not np.array_equal(ref.shape, t.shape):
                raise ValueError(f"bad teacher tensor {t.name}")
            # Bound scratch space even for the 248,320 x 2,560 tied embedding.
            data = np.empty(shape(t), dtype=np.uint8)
            for start in range(0, len(data), 8192):
                span = slice(start, start + 8192)
                w = torch.from_numpy(np.array(ref.data[span])).view(torch.bfloat16)
                data[span] = lowbit.quantize(kind, w.reshape(-1, int(t.shape[0])).to(device, torch.float32))
        else:
            data = np.load(trained / (t.name + ".npy"))
        if data.dtype != np.uint8 or data.shape != shape(t):
            raise ValueError(f"bad packed tensor {t.name}")
        return data

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "model.gguf"
        writer = gguf.GGUFWriter(path, "qwen35")
        for field in reader.fields.values():
            if field.name.startswith("GGUF.") or field.name in ("general.architecture", "general.file_type"):
                continue
            writer.add_key_value(field.name, field.contents(), field.types[0], sub_type=field.types[-1])
        writer.add_file_type(FILE_TYPES[kind])
        for t in reader.tensors:
            if t.name in names:
                writer.add_tensor_info(t.name, shape(t), np.dtype(np.uint8), int(np.prod(shape(t))), dtype)
            else:
                writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for t in reader.tensors:
                writer.write_tensor_data(replacement(t) if t.name in names else t.data)
        finally:
            writer.close()
        os.link(path, out)
    print(f"{out}: {len(names)} {dtype.name} tensors, {out.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", dest="kind", choices=lowbit.FORMATS, required=True)
    parser.add_argument("--scope", choices=("ffn", "all"), default="ffn",
                        help="all replaces every BF16 matrix, including the tied embedding")
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--teacher", type=Path, help="BF16 GGUF for PTQ")
    group.add_argument("--trained", type=Path, help="directory from qat.train")
    convert(**vars(parser.parse_args()))
