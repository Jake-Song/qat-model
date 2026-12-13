import math
import re
import struct

import numpy as np


def kld_size(ctx, chunks, vocab):
    row = 2 * (vocab + vocab % 2 + 4)
    return 20 + chunks * (4 * ctx + (ctx - ctx // 2 - 1) * row)


def read_ids(path, ctx, chunks, vocab):
    with path.open("rb") as f:
        if f.read(20) != struct.pack("<8siii", b"_logits_", ctx, vocab, chunks):
            raise ValueError("Missing KLD header or too few full chunks in corpus")
        if path.stat().st_size != kld_size(ctx, chunks, vocab):
            raise ValueError("Truncated or incompatible KLD file")
        ids = np.fromfile(f, dtype="<i4", count=ctx * chunks)
    if ids.min() < 0 or ids.max() >= vocab:
        raise ValueError("Invalid token IDs")
    return ids


def parse_kl(text):
    result = {}
    for key, pattern in {
        "ppl": r"Mean PPL\(Q\)",
        "ppl_base_compressed": r"Mean PPL\(base\)",
        "ppl_ratio": r"Mean PPL\(Q\)/PPL\(base\)",
        "mean_kld": r"Mean\s+KLD",
        "p999_kld": r"99\.9%\s+KLD",
        "top1_pct": "Same top p",
    }.items():
        matches = re.findall(pattern + r"\s*:\s*(\S+)", text)
        if len(matches) != 1 or not math.isfinite(value := float(matches[0])):
            raise ValueError(f"Missing or invalid {key}, inspect llama-perplexity log")
        result[key] = value
    if not 0 <= result["top1_pct"] <= 100 or min(result[k] for k in result if "ppl" in k) <= 0:
        raise ValueError("Invalid PPL or top-1")
    return result


def router_overlap(a, b, experts=256):
    for ids in (a, b):
        if ids.min() < 0 or ids.max() >= experts or (np.diff(np.sort(ids), axis=1) == 0).any():
            raise ValueError("Invalid router top-k")
    return float((a[:, :, None] == b[:, None, :]).any(axis=2).mean())


def layer_stats(base, dst, n, layers, width, moe):
    def load(folder, name, dtype, size):
        data = np.fromfile(folder / f"{name}-{i}.bin", dtype=dtype).reshape(n, size)
        if not np.isfinite(data).all():
            raise ValueError(f"Invalid tensor {name}-{i}")
        return data

    result = []
    for i in range(layers):
        a, b = [load(p, "l_out", "<f4", width).astype(np.float64) for p in (base, dst)]
        mse = np.mean((a - b)**2)
        energy = np.mean(a**2)
        item = dict(layer=i, mse=mse, nrmse=np.sqrt(mse / energy) if energy else None)
        if moe:
            item["router_overlap"] = router_overlap(*[
                load(p, "ffn_moe_topk", "<i4", 8) for p in (base, dst)])
        result.append(item)
    return result


def summarize(samples):
    out = {}
    for key in ("prefill_tps", "decode_tps", "e2e_output_tps", "e2e_ms", "first_content_ms"):
        x = np.array([s[key] for s in samples], dtype=float)
        if not np.isfinite(x).all() or x.min() <= 0:
            raise ValueError(f"Invalid speed metric {key}")
        out[key] = dict(mean=x.mean(), p50=np.median(x), p95=np.quantile(x, .95),
                        cv_pct=100*x.std(ddof=1)/x.mean())
    out["repeat_recommended"] = any(out[k]["cv_pct"] > 3 for k in
                                    ("prefill_tps", "decode_tps", "e2e_output_tps"))
    return out


def task_deltas(base, other):
    """Paired accuracy deltas. A net tie can hide many changed answers."""
    grouped = {}
    for a, b in zip(base, other, strict=True):
        if (a["id"], a["task"]) != (b["id"], b["task"]):
            raise ValueError("Unpaired tasks")
        grouped.setdefault(a["task"], []).append(int(b["correct"]) - int(a["correct"]))
    result = {}
    for task, deltas in grouped.items():
        n = len(deltas)
        result[task] = dict(n=n, lost=deltas.count(-1), gained=deltas.count(1),
                            delta_pp=100 * sum(deltas) / n)
    return result
