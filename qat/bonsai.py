"""Compare Qwen3.5-4B and Ternary Bonsai 2 4B in the same weight basis."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import tempfile

import gguf
import numpy as np

from qbench.weights import field_hash

Q2 = gguf.GGMLQuantizationType.Q2_0
TQ = gguf.GGMLQuantizationType.TQ1_0


class PrismHeader(gguf.GGUFReader):
    """Read offsets without passing Prism types 142/143 to upstream gguf-py."""

    def _build_tensors(self, start_offs, fields):
        self.entries = {}
        for f in fields:
            _, _, _, shape, kind, offset = f.parts
            if f.name in self.entries:
                raise ValueError(f.name)
            self.entries[f.name] = (shape.tolist(), int(kind[0]), start_offs + int(offset[0]))


def unpack_ptq1(raw):
    """Decode to unsigned trits for comparison with Q2_0. The byte product wraps."""
    powers = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    parts = [raw[:, None, a:b] * powers[None, :n, None]
             for a, b, n in ((0, 16, 5), (16, 24, 5), (24, 26, 4))]
    digits = np.concatenate([p.reshape(len(raw), -1) for p in parts], axis=1)
    return ((digits.astype(np.uint16) * 3) >> 8).astype(np.uint8)


def check_blocks(q, p, kind):
    """Compare two consecutive Q2_0 blocks to a single PrismML block."""
    if kind == 142:  # PQ2_0 starts with a scale, then 32 packed bytes in Q2_0 order
        return (np.all(q[:, :, :2] == p[:, None, :2]) and
                np.array_equal(q[:, :, 2:].reshape(len(q), 32), p[:, 2:]))
    if kind == 143:  # PTQ1_0 ends with a scale
        shifts = np.arange(0, 8, 2, dtype=np.uint8)
        codes = ((q[:, :, 2:, None] >> shifts) & 3).reshape(len(q), 128)
        return np.all(q[:, :, :2] == p[:, None, 26:]) and np.array_equal(codes, unpack_ptq1(p))
    raise ValueError(f"unsupported type {kind}")


def verify(q2, packed):
    """Check all codes, scales, higher-precision values and inference metadata."""
    compact = PrismHeader(packed)
    reader = gguf.GGUFReader(q2)
    if compact.entries.keys() != {t.name for t in reader.tensors}:
        raise ValueError("tensor names differ")
    for prefix in ("prism.", "tokenizer.", "qwen35.", "general.architecture"):
        if field_hash(compact, prefix) != field_hash(reader, prefix):
            raise ValueError(f"metadata mismatch for {prefix}")
    counts = Counter()
    for t in reader.tensors:
        shape, kind, offset = compact.entries[t.name]
        if shape != t.shape.tolist():
            raise ValueError(t.name)
        if t.tensor_type == Q2 and kind in (142, 143):
            size = 34 if kind == 142 else 28
            raw = t.data.reshape(-1, 2, 18)
            for i in range(0, len(raw), 16384):
                q = raw[i:i + 16384]
                p = compact.data[offset + i*size:offset + (i+len(q))*size].reshape(len(q), size)
                if not check_blocks(q, p, kind):
                    raise ValueError(f"scale or ternary code mismatch at {t.name}, group range starting at {i}")
            counts["groups"] += len(raw)
        elif kind == 0 and t.tensor_type.name == "F32":
            if not np.array_equal(compact.data[offset:offset+t.n_bytes], t.data.view(np.uint8).reshape(-1)):
                raise ValueError(t.name)
            counts["f32"] += int(t.n_elements)
        else:
            raise ValueError(f"unexpected types for {t.name}")
    print(json.dumps(dict(tensors=len(reader.tensors), trits=128*counts["groups"], **counts)))


def repack(data):
    """Re-encode TQ1_0 as Q2_0 and verify every reconstructed value, including zeros."""
    out = np.empty((len(data), data.shape[1] // 54 * 72), dtype=np.uint8)
    step = max(1, (1 << 20) // (data.shape[1] // 54 * 256))
    for start in range(0, len(data), step):
        span = slice(start, start + step)
        values = gguf.dequantize(data[span].reshape(1, -1), TQ)
        encoded = gguf.quantize(values, Q2)
        if not np.array_equal(gguf.dequantize(encoded, Q2), values):
            raise ValueError("Q2_0 repack changed ternary weights")
        out[span] = encoded.reshape(-1, out.shape[1])
    return out


@contextmanager
def q2_writer(reader, dest, *, rotate=False):
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "repack.gguf"
        writer = gguf.GGUFWriter(path, reader.get_field("general.architecture").contents())
        control = reader.get_field("prism.hadamard.version") is not None
        for f in reader.fields.values():
            if f.name.startswith("GGUF.") or f.name in ("general.architecture", "general.file_type"):
                continue
            if control and f.name == "general.name":
                continue
            if not rotate and f.name.startswith("prism.hadamard."):
                continue
            writer.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1])
        if control:
            writer.add_name("Qwen3.5-4B local " + dest.stem)
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q2_0)
        for t in reader.tensors:
            if t.tensor_type == TQ:
                shape = (len(t.data), t.data.shape[1] // 54 * 72)
                writer.add_tensor_info(t.name, shape, t.data.dtype, shape[0] * shape[1], Q2)
            else:
                writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            yield writer.write_tensor_data
        finally:
            writer.close()
        os.link(path, dest)


def repack_model(source, dest):
    """Keep our baseline on the same llama.cpp CUDA kernels as Bonsai."""
    reader = gguf.GGUFReader(source)
    if {t.tensor_type.name for t in reader.tensors} != {"TQ1_0", "F32"}:
        raise ValueError("expected the full ternary PTQ model")
    with q2_writer(reader, dest) as write:
        for t in reader.tensors:
            write(repack(t.data) if t.tensor_type == TQ else t.data)


def hadamard(n):
    h = np.ones((1, 1), dtype=np.float32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    if len(h) != n:
        raise ValueError("expected a power of two")
    return h / np.float32(n ** .5)


def rotate_weight(x, signs, h, gdn=False):
    """Fold R^T into W (Prism computes W' R x). Undo ggml's GDN head tiling first."""
    if gdn:
        x = x.reshape(-1, 2, 16, 128).swapaxes(1, 2).reshape(x.shape)
    return ((x * signs).reshape(-1, len(h)) @ h).reshape(x.shape)


def fit(x, keep=None):
    """Same eight least-squares updates as lowbit.fit, on groups of 128."""
    a = np.abs(x)
    d = 1.5 * a.mean(axis=1, keepdims=True)
    for _ in range(8):
        mask = a > .5 * d
        if keep is not None:
            mask |= keep
        d = (a * mask).sum(1, keepdims=True) / np.maximum(mask.sum(1, dtype=np.float32, keepdims=True), 1)
    d = d.astype(np.float16).astype(np.float32)
    if keep is not None:
        d = np.maximum(d, np.float32(np.finfo(np.float16).smallest_subnormal))
    codes = np.sign(x) * (a > .5 * d) if keep is None else capped_codes(x, d, keep)
    return codes * d, d


def capped_codes(x, d, keep):
    """Nearest ternary codes, retaining at least the 86 largest magnitudes per group."""
    return np.copysign(np.float32(1), x) * ((np.abs(x) > .5 * d) | keep)


def swaps(x, y, scale):
    """Hold signs or scales fixed to isolate their effect, using the same BF16 targets."""
    a = np.abs(x)
    keep = a >= np.partition(a, 42, axis=1)[:, 42:43]
    capped, d = fit(x, keep)
    codes = np.sign(y)
    refit = (codes * x).sum(1, keepdims=True) / (codes != 0).sum(1, dtype=np.float32, keepdims=True)
    refit = refit.astype(np.float16).astype(np.float32)
    if not np.isfinite(refit).all() or not np.isfinite(d).all():
        raise ValueError("non-finite scale")
    # A few official trit vectors have a nonpositive dot product with the BF16
    # reference. Constrain the LS fit to strictly positive, representable scales.
    clipped = int(np.count_nonzero(refit <= 0))
    refit = np.maximum(refit, np.float32(np.finfo(np.float16).smallest_subnormal))
    recode = capped_codes(x, scale, keep) * scale
    stats = Counter(capped_code_match=int(np.count_nonzero(np.sign(capped) == codes)),
                    capped_scale_l1=float(np.abs(d - scale).sum(dtype=float)),
                    capped_zero=int(np.count_nonzero(capped == 0)),
                    recode_match=int(np.count_nonzero(np.sign(recode) == codes)),
                    refit_scale_l1=float(np.abs(refit - scale).sum(dtype=float)), refit_clipped=clipped)
    return dict(capped=capped, refit=codes * refit, recode=recode), stats


def rotations(reader):
    meta = {k.removeprefix("prism.hadamard."): f.contents() for k, f in reader.fields.items()
            if k.startswith("prism.hadamard.")}
    if not (meta["tied_output"] and meta["version"] == 2 and meta["gdn_v_grouped"]
            and meta["block_size"] == 512 and meta["transform"] == "normalized-sylvester-walsh-hadamard"
            and meta["sign_mode"] == "explicit" and meta["axis"] == "input-last-dimension"
            and meta["inverse_weight_names"] == ["token_embd.weight"]):
        raise ValueError("expected Ternary Bonsai 2 4B")
    names = set(meta["weight_names"] + meta["inverse_weight_names"])
    if names != {t.name for t in reader.tensors if t.tensor_type == Q2}:
        raise ValueError("inconsistent rotated tensor inventory")
    widths = meta["sign_widths"]
    values = np.array(meta["sign_values"], np.float32)
    if len(values) != sum(widths) or not (np.abs(values) == 1).all():
        raise ValueError("invalid signs")
    return dict(zip(widths, np.split(values, np.cumsum(widths)[:-1]), strict=True))


def decode_groups(data):
    raw = data.reshape(-1, 2, 18)
    scales = raw[:, :, :2].copy().view(np.float16).reshape(-1, 2)
    if not np.array_equal(scales[:, 0], scales[:, 1]):
        raise ValueError("Q2_0 halves have different scales")
    d = scales[:, :1].astype(np.float32)
    y = gguf.dequantize(data.reshape(1, -1), Q2).reshape(-1, 128)
    if not np.isfinite(y).all() or (d <= 0).any() or (np.abs(y) > d).any():
        raise ValueError("expected positive scales and ternary values")
    return y, d


def measure(x, y, scale, ptq, fitted, original):
    """Additive statistics over aligned 128-weight groups."""
    zero = (y == 0).sum(axis=1)
    a = np.abs(x)
    ans = Counter(elements=x.size, groups=len(x), zero=int(zero.sum()), zero42=int((zero == 42).sum()),
                  zero_gt42=int((zero > 42).sum()), energy=float(np.square(x).sum(dtype=float)),
                  bonsai_energy=float(np.square(y).sum(dtype=float)), dot=float((x*y).sum(dtype=float)),
                  ptq_sse=float(np.square(x-ptq).sum(dtype=float)), scale_sum=float(scale.sum(dtype=float)))
    for key, w in (("original", original), ("rotated", x)):
        # Average of within-group peak/RMS, independent of weight magnitude.
        rms = np.sqrt(np.square(w).mean(1))
        ratio = np.divide(np.abs(w).max(1), rms, out=np.zeros_like(rms), where=rms != 0)
        ans[key + "_peak_rms"] = float(ratio.sum(dtype=float))
    for key, d in (("absmax", a.max(1, keepdims=True)), ("absmean", a.mean(1, keepdims=True)),
                   ("ls", fitted)):
        ans[key + "_scale_l1"] = float(np.abs(d - scale).sum(dtype=float))
        ans[key + "_code_match"] = int(np.count_nonzero(np.sign(y) == np.sign(x) * (a > .5*d)))
    return ans


def summarize(s):
    ans = dict(elements=s["elements"], groups=s["groups"], zero_frac=s["zero"] / s["elements"],
               zero42_frac=s["zero42"] / s["groups"], zero_gt42=s["zero_gt42"],
               cosine=s["dot"] / (s["energy"] * s["bonsai_energy"]) ** .5,
               nrmse=((s["energy"] + s["bonsai_energy"] - 2*s["dot"]) / s["energy"]) ** .5,
               ptq_nrmse=(s["ptq_sse"] / s["energy"]) ** .5)
    for key in ("absmax", "absmean", "ls"):
        ans[key] = dict(code_match=s[key + "_code_match"] / s["elements"],
                        scale_relative_l1=s[key + "_scale_l1"] / s["scale_sum"])
    for key in ("original", "rotated"):
        ans[key + "_peak_rms"] = s[key + "_peak_rms"] / s["groups"]
    if "capped_zero" in s:
        ans["capped"] = dict(code_match=s["capped_code_match"] / s["elements"],
                             scale_relative_l1=s["capped_scale_l1"] / s["scale_sum"],
                             zero_frac=s["capped_zero"] / s["elements"])
        ans["recode_match"] = s["recode_match"] / s["elements"]
        ans["refit_relative_l1"] = s["refit_scale_l1"] / s["scale_sum"]
        ans["refit_clipped"] = s["refit_clipped"]
    return ans


def vocabulary(reader):
    """The token IDs used for logits must refer to the same vocabulary in both models."""
    names = ("model", "pre", "tokens", "token_type", "merges", "eos_token_id")
    keys = ["tokenizer.ggml." + name for name in names]
    if any(reader.get_field(k) is None for k in keys):
        raise ValueError("incomplete Qwen tokenizer")
    return {k: field_hash(reader, k) for k in keys}


def analyze(source, bonsai, out, controls, swap):
    out.mkdir(parents=True, exist_ok=False)
    reference = gguf.GGUFReader(source)
    original = {t.name: t for t in reference.tensors}
    vocab = vocabulary(reference)
    del reference
    reader = gguf.GGUFReader(bonsai)
    if vocabulary(reader) != vocab:
        raise ValueError("unaligned token IDs or merges")
    if set(original) != {t.name for t in reader.tensors}:
        raise ValueError("unaligned model inventories")
    signs = rotations(reader)
    h = hadamard(512)
    total, tensors, other = Counter(), {}, {}
    with ExitStack() as stack:
        names = ["plain", "rotated", "restore"] if controls else []
        if swap:
            names.extend(["capped", "refit", "recode"])
        writers = {name: stack.enter_context(q2_writer(reader, out / (name + ".gguf"), rotate=name != "plain"))
                   for name in names}
        for t in reader.tensors:
            ref = original[t.name]
            if not np.array_equal(t.shape, ref.shape):
                raise ValueError(t.name)
            if t.tensor_type != Q2:
                bf = gguf.dequantize(ref.data, ref.tensor_type)
                if t.tensor_type.name != "F32" or bf.shape != t.data.shape:
                    raise ValueError(t.name)
                other[t.name] = dict(changed=int((bf != t.data).sum()), elements=bf.size,
                                     max_abs=float(np.abs(bf - t.data).max()))
                for write in writers.values():
                    write(bf)
                continue
            if ref.tensor_type.name != "BF16":
                raise ValueError(t.name)
            cols = int(t.shape[0])
            outputs = {name: np.empty_like(t.data, subok=False) for name in names if name != "restore"}
            step = (1 << 20) // cols
            stats = Counter()
            for start in range(0, len(t.data), step):
                span = slice(start, start + step)
                bf = gguf.dequantize(ref.data[span].reshape(1, -1), ref.tensor_type).reshape(-1, cols)
                x = rotate_weight(bf, signs[cols], h, t.name.endswith(".ssm_out.weight")).reshape(-1, 128)
                y, scale = decode_groups(t.data[span])
                ptq, fitted = fit(x)
                stats.update(measure(x, y, scale, ptq, fitted, bf.reshape(-1, 128)))
                values = {}
                if controls:
                    values.update(plain=fit(bf.reshape(-1, 128))[0], rotated=ptq)
                if swap:
                    more, extra = swaps(x, y, scale)
                    stats.update(extra)
                    values.update(more)
                for name, w in values.items():
                    encoded = gguf.quantize(w.reshape(1, -1), Q2)
                    outputs[name][span] = encoded.reshape(-1, t.data.shape[1])
            total.update(stats)
            tensors[t.name] = summarize(stats)
            for name, write in writers.items():
                write(t.data if name == "restore" else outputs[name])
            print(t.name, stats["elements"], tensors[t.name]["cosine"], flush=True)
    result = dict(total=summarize(total), matrices=tensors, f32=other, vocabulary=vocab)
    (out / "weights.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["total"])


def family(name):
    if name == "token_embd.weight":
        return "embedding"
    if ".ffn_" in name:
        return "ffn"
    if name.endswith((".attn_gate.weight", ".attn_qkv.weight", ".ssm_out.weight")):
        return "gdn"
    if name.endswith((".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight")):
        return "attention"
    raise ValueError(f"unknown projection {name}")


def split(restore, recode, out):
    """Recompute only one family of codes at a time, keeping all scales and F32s fixed."""
    base = gguf.GGUFReader(restore)
    alt = gguf.GGUFReader(recode)
    if field_hash(base, "prism.") != field_hash(alt, "prism."):
        raise ValueError("rotation mismatch")
    counts = Counter(family(t.name) for t in base.tensors if t.tensor_type == Q2)
    if counts != dict(embedding=1, ffn=96, gdn=72, attention=32):
        raise ValueError("expected 201 Qwen3.5-4B ternary matrices")
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        writers = {k: stack.enter_context(q2_writer(base, out / (k + ".gguf"), rotate=True)) for k in counts}
        for a, b in zip(base.tensors, alt.tensors, strict=True):
            if a.name != b.name or a.tensor_type != b.tensor_type or a.data.shape != b.data.shape:
                raise ValueError("tensor mismatch")
            selected = None
            if a.tensor_type == Q2:
                if not np.array_equal(a.data.reshape(-1, 18)[:, :2], b.data.reshape(-1, 18)[:, :2]):
                    raise ValueError(f"scales differ for {a.name}")
                selected = family(a.name)
            elif not np.array_equal(a.data, b.data):
                raise ValueError(f"F32 values differ for {a.name}")
            for key, write in writers.items():
                write(b.data if key == selected else a.data)
    print(dict(counts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    sub = commands.add_parser("repack")
    sub.add_argument("source", type=Path)
    sub.add_argument("dest", type=Path)
    sub = commands.add_parser("verify")
    sub.add_argument("q2", type=Path)
    sub.add_argument("packed", type=Path, help="PTQ1_0 or PQ2_0 file")
    sub = commands.add_parser("split", help="isolate code changes to one projection family at a time")
    sub.add_argument("restore", type=Path)
    sub.add_argument("recode", type=Path)
    sub.add_argument("out", type=Path)
    sub = commands.add_parser("analyze")
    sub.add_argument("bf16", type=Path)
    sub.add_argument("bonsai", type=Path)
    sub.add_argument("out", type=Path)
    sub.add_argument("--controls", action="store_true", help="also write plain, rotated and restored-F32 controls")
    sub.add_argument("--swaps", action="store_true", help="test the zero cap, fixed codes and fixed scales")
    args = p.parse_args()
    if args.mode == "repack":
        repack_model(args.source, args.dest)
    elif args.mode == "verify":
        verify(args.q2, args.packed)
    elif args.mode == "split":
        split(args.restore, args.recode, args.out)
    else:
        analyze(args.bf16, args.bonsai, args.out, args.controls, args.swaps)


if __name__ == "__main__":
    main()
