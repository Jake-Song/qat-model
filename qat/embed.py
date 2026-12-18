"""Run the teacher once, then quantize the tied embedding/output matrix with GPTQ."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import gptq, model, q4k


@torch.no_grad()
def hidden(weights, tokens, path, batch=16, layers=None):
    """Final normalized hidden states, one block on the GPU at a time."""
    h = np.lib.format.open_memmap(path, "w+", np.float16, (*tokens.shape, 2560))
    embed = weights.load("token_embd.weight", "cpu", torch.float16)
    for i in range(0, len(tokens), batch):
        h[i:i + batch] = embed[torch.from_numpy(tokens[i:i + batch].astype(np.int64))].numpy()
    del embed
    for n in range(weights.layers):
        w = weights.block(n)
        for i in range(0, len(tokens), batch):
            x = torch.from_numpy(np.array(h[i:i + batch])).cuda().float()
            h[i:i + batch] = model.block(w, x).half().cpu().numpy()
        print("layer", n, flush=True)
    norm = weights.load("output_norm.weight")
    for i in range(0, len(tokens), batch):
        x = torch.from_numpy(np.array(h[i:i + batch])).cuda().float()
        h[i:i + batch] = model.rms(x, norm).half().cpu().numpy()
    return h


@torch.no_grad()
def mean_kl(x, y, output_x, output_y, step=128):
    """KL(teacher x @ output_x || student y @ output_y), both outputs FP16 on the GPU."""
    total = 0.
    for i in range(0, len(x), step):
        p, q = ((h[i:i + step].cuda().half() @ w.T).float().log_softmax(-1)
                for h, w in ((x, output_x), (y, output_y)))
        total += (p.exp() * (p - q)).sum().item()
    return total / len(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "base", "tokens", "lib", "out", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sequences", type=int, default=1536)
    p.add_argument("--val", type=int, default=32)
    p.add_argument("--input-weight", type=float, default=.01,
                   help="extra diagonal for the input-embedding role, relative to the mean")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokens = np.load(args.tokens)[:args.sequences]
    teacher, base = model.Weights(args.teacher), model.Weights(args.base)
    path = args.work / "teacher-final.npy"
    h = np.load(path, mmap_mode="r") if path.exists() else hidden(teacher, tokens, path)
    with torch.no_grad():
        H = torch.zeros(2560, 2560, device="cuda")
        for i in range(0, len(h) - args.val, 16):
            x = torch.from_numpy(np.array(h[i:i + 16])).cuda().float().reshape(-1, 2560)
            H.addmm_(x.T, x)
        data = gptq.quantize(args.lib, teacher.load("token_embd.weight", "cpu"), H, damp=args.input_weight)
    np.save(args.out, data)
    val = torch.from_numpy(np.array(h[-args.val:])).reshape(-1, 2560)[::4]
    full = teacher.load("token_embd.weight", dtype=torch.float16)
    ours = torch.cat([q4k.decode(*q4k.unpack(data[j:j + 8192])).reshape(-1, 2560).half()
                      for j in range(0, len(data), 8192)])
    for label, w in (("base", base.load("token_embd.weight", "cpu", torch.float16)), ("gptq", ours)):
        w = w.cuda()
        print(label, "output KL on held-out teacher states", mean_kl(val, val, full, w),
              flush=True)
        del w


if __name__ == "__main__":
    main()
