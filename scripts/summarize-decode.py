"""Summarize the decode tail of the native Qwen3.5-4B CUPTI TSV, excluding prompt steps."""
import argparse
from collections import Counter
import csv
import json
import re
from statistics import mean


def graph_traffic(path, peak_gbs):
    """Parse three full-graph samples from ncu --csv --print-units base."""
    graphs = {}
    headers = None
    with open(path) as f:
        for row in csv.reader(f):
            if row and row[0] == "ID":
                headers = row
            elif headers and row and row[0].isdigit():
                fields = dict(zip(headers, row))
                if fields["Kernel Name"] != "graph":
                    continue
                metric = fields["Metric Name"]
                if metric in ("dram__bytes_read.sum", "dram__bytes_write.sum"):
                    if fields["Metric Unit"] != "byte":
                        raise ValueError("expected ncu --print-units base")
                    key = (fields["Process ID"], fields["ID"])
                    graphs.setdefault(key, {})[metric] = int(fields["Metric Value"].replace(",", ""))
    if len(graphs) != 3 or any(len(v) != 2 for v in graphs.values()):
        raise ValueError("expected DRAM read and write counters for three decode graphs")
    totals = [sum(metrics.values()) for metrics in graphs.values()]
    return dict(bytes_per_graph=totals, mean_bytes=mean(totals),
                fixed_traffic_tok_s=peak_gbs * 1e9 / mean(totals))


def group(name):
    if "4gemvI" in name:
        if "WeightE1" in name:
            return "q8_in" if "ELi2560" in name else "q8_out"
        if "OutE2" in name:
            return "q4_gate_up"
        return "q4_down" if "ELi9216" in name else "q4_logits"
    return re.sub(r"^_ZN\d+(?:kernels|quant)\d+", "", name).split("I")[0].split("E")[0]


def streaming_model(prompt, generate, kernel_ms, peak_gbs):
    """Main payload at batch 1, assuming no cross-step reuse. Not DRAM counters."""
    weights = {
        "q8_in": (24 * 12352 + 8 * 10240) * 2560 // 32 * 34,
        "q8_out": 32 * 4096 * 2560 // 32 * 34,
        "q4_gate_up": 64 * 9216 * 2560 // 256 * 144,
        "q4_down": 32 * 9216 * 2560 // 256 * 144,
        "q4_logits": 248320 * 2560 // 256 * 144,
    }
    state = 24 * 32 * 128 * 128 * 4 * 2
    # Past keys and values read once, new row written once and consumed from cache.
    kv = 8 * 2 * 4 * 256 * 2 * (2 * prompt + generate + 1) // 2
    total = sum(weights.values()) + state + kv
    return dict(weight_bytes=weights, state_bytes=state, mean_kv_bytes=kv,
                total_bytes=total, spec_tok_s=peak_gbs * 1e9 / total,
                effective_weight_GB_s={k: b / (kernel_ms[k] * 1e6) for k, b in weights.items()})


def summarize(path, prompt, generate, peak_gbs):
    steps = prompt + generate
    per_step = 317
    records = []
    with open(path) as f:
        for line in f:
            start, end, _, _, _, name = line.rstrip().split("\t")
            records.append((int(start), int(end), group(name)))
    if len(records) != steps * per_step:
        raise ValueError(f"expected {steps * per_step} kernels, found {len(records)}")
    records.sort()
    decode = records[-generate * per_step:]
    elapsed = Counter()
    counts = Counter()
    for i, (start, end, label) in enumerate(decode):
        if (i % per_step == 0) != (label == "embed_q4k"):
            raise ValueError("unexpected step boundary")
        if (i % per_step == per_step - 1) != (label == "sample_final"):
            raise ValueError("unexpected sampling boundary")
        counts[label] += 1
        elapsed[label] += end - start
    if any(n % generate for n in counts.values()):
        raise ValueError("uneven kernel counts")
    kernel_ms = {k: ns / (1e6 * generate) for k, ns in elapsed.most_common()}
    span = sum(decode[i + per_step - 1][1] - decode[i][0] for i in range(0, len(decode), per_step))
    gap = (decode[-1][1] - decode[0][0] - span) / (generate - 1)
    return dict(steps=generate, peak_GB_s=peak_gbs, calls_per_step={k: n // generate for k, n in counts.items()},
                kernel_ms=kernel_ms, kernels_total_ms=sum(kernel_ms.values()),
                gemv_ms=sum(v for k, v in kernel_ms.items() if k.startswith(("q4_", "q8_"))),
                within_step_gaps_ms=(span - sum(elapsed.values())) / (generate * 1e6),
                between_step_gap_ms=gap / 1e6,
                streaming_model=streaming_model(prompt, generate, kernel_ms, peak_gbs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tsv")
    p.add_argument("--prompt", type=int, default=2048)
    p.add_argument("--generate", type=int, default=256)
    p.add_argument("--ncu", help="Nsight Compute CSV for first, middle and last decode steps")
    p.add_argument("--peak-gbs", type=float, default=300., help="GPU peak DRAM bandwidth in decimal GB/s (default L4)")
    args = p.parse_args()
    if not 0 < args.peak_gbs < float("inf"):
        p.error("peak bandwidth must be positive and finite")
    if args.prompt < 1 or args.generate < 2:
        p.error("need at least one prompt token and two generated tokens")
    result = summarize(args.tsv, args.prompt, args.generate, args.peak_gbs)
    if args.ncu:
        result["measured_dram"] = graph_traffic(args.ncu, args.peak_gbs)
    print(json.dumps(result, indent=2))
