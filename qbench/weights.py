"""Inspect GGUFs without loading a full model in RAM."""
from collections import Counter
from hashlib import file_digest, sha256
import math
import re

import gguf
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def shards(path):
    match = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    prefix, count = match.groups()
    return [path.with_name(f"{prefix}-{i:05}-of-{count}.gguf")
            for i in range(1, int(count) + 1)]


def field_hash(reader, prefix):
    h = sha256()
    for name, field in sorted(reader.fields.items()):
        if name.startswith(prefix):
            size = sum(p.nbytes for p in field.parts)
            h.update(reader.data[field.offset:field.offset + size])
    return h.hexdigest()


def inspect(path):
    files = shards(path)
    tensors = {}
    records = []
    for i, shard in enumerate(files):
        reader = gguf.GGUFReader(shard)
        if reader.byte_order != "I":
            raise ValueError("Only native-endian GGUF files supported")
        if i == 0:
            arch = reader.get_field("general.architecture").contents()
            width = reader.get_field(f"{arch}.embedding_length").contents()
            mtp = reader.get_field(f"{arch}.nextn_predict_layers")
            n_mtp = mtp.contents() if mtp else 0
            meta = dict(architecture=arch, width=width, nextn_layers=n_mtp,
                        tokenizer=field_hash(reader, "tokenizer.ggml."),
                        template=field_hash(reader, "tokenizer.chat_template"),
                        layers=reader.get_field(f"{arch}.block_count").contents() - n_mtp,
                        vocab=len(reader.get_field("tokenizer.ggml.tokens").data))
        split = reader.get_field("split.count")
        if split and split.contents() != len(files):
            raise ValueError(f"Pass first shard of {path}")
        for tensor in reader.tensors:
            if tensor.name in tensors:
                raise ValueError(f"Duplicate tensor {tensor.name}")
            tensors[tensor.name] = tensor
        records.append(dict(path=str(shard), size=shard.stat().st_size, sha256=digest(shard)))
    meta.update(files=records, types=dict(Counter(t.tensor_type.name for t in tensors.values())),
                tensor_bytes=sum(t.n_bytes for t in tensors.values()),
                tensors={n: dict(dtype=t.tensor_type.name, shape=t.shape.tolist(), bytes=t.n_bytes)
                         for n, t in tensors.items()})
    return meta, tensors


def check_compatible(ref, other):
    for key in ("architecture", "tokenizer", "width", "layers", "vocab"):
        if ref[key] != other[key]:
            raise ValueError(f"Cannot pair models with different {key}")
    for name in ref["tensors"].keys() & other["tensors"].keys():
        if ref["tensors"][name]["shape"] != other["tensors"][name]["shape"]:
            raise ValueError(f"Shape mismatch in {name}")


def errors(sse, energy, count):
    if count == 0 or not math.isfinite(sse + energy):
        raise ValueError("Empty or nonfinite weight comparison")
    return dict(elements=int(count), mse=sse / count,
                nrmse=math.sqrt(sse / energy) if energy else None)


def weight_errors(ref, quant):
    """Report all aligned tensors, plus a Q8-only aggregate. Never average layer means."""
    total = np.zeros(3)
    q8 = np.zeros(3)
    by_tensor = {}
    for name, dst in quant.items():
        if name not in ref:
            continue
        src = ref[name]
        if not np.array_equal(src.shape, dst.shape):
            raise ValueError(f"Shape mismatch in {name}")
        a, b = (t.data.reshape(-1, t.data.shape[-1]) for t in (src, dst))
        sse = energy = 0.0
        step = max(1, (1 << 20) // int(src.shape[0]))
        for i in range(0, len(a), step):
            x = gguf.dequantize(a[i:i+step], src.tensor_type).astype(np.float64)
            y = gguf.dequantize(b[i:i+step], dst.tensor_type).astype(np.float64)
            sse += np.sum(np.square(x - y))
            energy += np.sum(np.square(x))
        by_tensor[name] = errors(sse, energy, src.n_elements)
        total += (sse, energy, src.n_elements)
        if dst.tensor_type.name == "Q8_0":
            q8 += (sse, energy, src.n_elements)
    return dict(aligned=errors(*total), q8=errors(*q8) if q8[2] else None,
                missing=sorted(ref.keys() - quant.keys()), extra=sorted(quant.keys() - ref.keys()),
                by_tensor=by_tensor)


def bit_match(local, other):
    """Compare stored bytes, including signed zero, without re-quantization."""
    blocks = codes = scales = 0
    skipped = []
    for name in sorted(local.keys() | other.keys()):
        a, b = local.get(name), other.get(name)
        if a is None or b is None or a.tensor_type != b.tensor_type:
            skipped.append(name)
            continue
        if a.tensor_type.name != "Q8_0":
            continue
        x, y = a.data.reshape(-1, 34), b.data.reshape(-1, 34)
        if x.shape != y.shape:
            raise ValueError(name)
        for i in range(0, len(x), 65536):
            eq = x[i:i+65536] == y[i:i+65536]
            blocks += len(eq)
            scales += np.count_nonzero(eq[:, :2].all(axis=1))
            codes += np.count_nonzero(eq[:, 2:])
    if not blocks:
        raise ValueError("No common Q8_0 tensors")
    return dict(blocks=blocks, scale_match=scales / blocks, code_match=codes / (blocks * 32),
                different_type_or_missing=skipped)
