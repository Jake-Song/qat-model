"""KL of several GGUFs against BF16 on one text, with a paired bootstrap over chunks."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from qbench.metrics import parse_kl


def chunk_kl(text):
    """Per-chunk KL from llama-perplexity's running averages."""
    rows = re.findall(r"^\s*(\d+)\s+\S+\s+±\s+\S+\s+\S+\s+±\s+\S+\s+(\S+)\s+±", text, re.M)
    running = np.array([float(v) for _, v in rows])
    if [int(i) for i, _ in rows] != list(range(1, len(rows) + 1)) or not len(rows):
        raise ValueError("Cannot parse per-chunk KL")
    total = running * np.arange(1, len(rows) + 1)
    return np.diff(total, prepend=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--teacher-gpu-layers", default="999")
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--chunks", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("models", nargs="+", metavar="ID=PATH", help="the first model is the reference")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "teacher.kld"

    def run(model, layers, log, extra=()):
        cmd = [args.bin / "llama-perplexity", "-m", model, "-ngl", layers, "-t", "8", "-fa", "on",
               "-fit", "off", "-ctk", "f16", "-ctv", "f16", "-c", str(args.ctx), "-b", str(args.ctx),
               "-ub", "512", "--chunks", str(args.chunks), "-f", args.text,
               "--kl-divergence-base", cache, *extra]
        text = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True,
                              text=True, errors="replace").stdout
        (args.out / log).write_text(text)
        return text

    if not cache.exists():
        run(args.teacher, args.teacher_gpu_layers, "teacher.log")
    models = dict(m.split("=", 1) for m in args.models)
    result, chunks = {}, {}
    for name, path in models.items():
        log = args.out / f"{name}.log"
        text = log.read_text() if log.exists() else run(path, "999", log.name, ["--kl-divergence"])
        result[name] = parse_kl(text) | {"file_bytes": Path(path).stat().st_size}
        chunks[name] = chunk_kl(text)
    ref = chunks[next(iter(models))]
    pick = np.random.default_rng(0).integers(0, len(ref), (10000, len(ref)))
    for name, kl in chunks.items():
        ratio = kl[pick].sum(1) / ref[pick].sum(1)
        result[name].update(kl_change_pct=100 * (kl.sum() / ref.sum() - 1),
                            change_ci95_pct=(100 * (np.quantile(ratio, [.025, .975]) - 1)).tolist(),
                            better_chunks=f"{int((kl < ref).sum())}/{len(ref)}")
        r = result[name]
        print(f"{name:8s} KL {r['mean_kld']:.6f} ({r['kl_change_pct']:+.1f}%, 95% CI "
              f"{r['change_ci95_pct'][0]:+.1f}..{r['change_ci95_pct'][1]:+.1f}) p99.9 {r['p999_kld']:.3f} "
              f"PPL {r['ppl']:.4f} top1 {r['top1_pct']:.2f}% {r['file_bytes']/1e9:.2f}GB better {r['better_chunks']}")
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
