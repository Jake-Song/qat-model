"""Inspect GGUFs without loading a full model in RAM."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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


def field_hash(reader, prefix, *, unpadded=False):
    h = sha256()
    for name, field in sorted(reader.fields.items()):
        if name.startswith(prefix):
            # Explicit false flags equal llama.cpp's qwen35 defaults. NFC can change
            # the IDs of unnormalized text, so server.evaluate compares every task ID.
            if unpadded and (name in ("tokenizer.ggml.padding_token_id", "tokenizer.ggml.normalizer.nfc") or
                             (name in ("tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token",
                                       "tokenizer.ggml.clean_spaces") and not field.contents())):
                continue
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
            pad = reader.get_field("tokenizer.ggml.padding_token_id")
            bos = reader.get_field("tokenizer.ggml.add_bos_token")
            nfc = reader.get_field("tokenizer.ggml.normalizer.nfc")
            meta = dict(architecture=arch, width=width, nextn_layers=n_mtp,
                        tokenizer=field_hash(reader, "tokenizer.ggml."),
                        unpadded_tokenizer=field_hash(reader, "tokenizer.ggml.", unpadded=True),
                        padding_token_id=pad.contents() if pad else None,
                        add_bos_token=bos.contents() if bos else None,
                        normalizer_nfc=nfc.contents() if nfc else None,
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


def ggml_shape(shape):
    # llama-quantize omits trailing singleton axes, e.g. [2048, 1] -> [2048].
    # Keep all internal axes and retain the raw GGUF shape in the audit files.
    dims = tuple(shape)
    return dims + (1,) * (4 - len(dims))


def check_compatible(ref, other):
    for key in ("architecture", "tokenizer", "width", "layers", "vocab"):
        # No padded prompts. server.evaluate also checks each actual prompt ID.
        if (key == "tokenizer" and ref["architecture"] == "qwen35" and
                ref.get("unpadded_tokenizer") and
                ref["unpadded_tokenizer"] == other.get("unpadded_tokenizer")):
            continue
        if ref[key] != other[key]:
            raise ValueError(f"Cannot pair models with different {key}")
    for name in ref["tensors"].keys() & other["tensors"].keys():
        if ggml_shape(ref["tensors"][name]["shape"]) != ggml_shape(other["tensors"][name]["shape"]):
            raise ValueError(f"Shape mismatch in {name}")


def errors(sse, energy, count):
    if count == 0 or not math.isfinite(sse + energy):
        raise ValueError("Empty or nonfinite weight comparison")
    return dict(elements=int(count), mse=sse / count,
                nrmse=math.sqrt(sse / energy) if energy else None)


def weight_errors(ref, quant, threads=1):
    """Report all aligned tensors, plus a Q8-only aggregate. Never average layer means."""
    total = np.zeros(3)
    q8 = np.zeros(3)
    by_tensor = {}

    def compare(name):
        dst = quant[name]
        src = ref[name]
        if ggml_shape(src.shape) != ggml_shape(dst.shape):
            raise ValueError(f"Shape mismatch in {name}")
        a, b = (t.data.reshape(-1, t.data.shape[-1]) for t in (src, dst))
        sse = energy = 0.0
        step = max(1, (1 << 20) // int(src.shape[0]))
        for i in range(0, len(a), step):
            # gguf splits 2D inputs every 16 rows. A single logical row of
            # complete blocks avoids thousands of Python calls per tensor.
            x = gguf.dequantize(a[i:i+step].reshape(1, -1), src.tensor_type).astype(np.float64)
            y = gguf.dequantize(b[i:i+step].reshape(1, -1), dst.tensor_type).astype(np.float64)
            np.subtract(x, y, out=y)
            sse += np.sum(np.square(y, out=y))
            energy += np.sum(np.square(x, out=x))
        return name, sse, energy

    # Tensor-level parallelism keeps each reduction in the same order.
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for name, sse, energy in pool.map(compare, (n for n in quant if n in ref)):
            count = ref[name].n_elements
            by_tensor[name] = errors(sse, energy, count)
            total += (sse, energy, count)
            if quant[name].tensor_type.name == "Q8_0":
                q8 += (sse, energy, count)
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
            scales += np.count_nonzero(eq[:, 0] & eq[:, 1])
            codes += np.count_nonzero(eq[:, 2:])
    if not blocks:
        raise ValueError("No common Q8_0 tensors")
    return dict(blocks=blocks, scale_match=scales / blocks, code_match=codes / (blocks * 32),
                different_type_or_missing=skipped)
