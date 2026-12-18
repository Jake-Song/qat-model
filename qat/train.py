"""Layer-wise Q4_K quantization-aware training of every FFN against the BF16 teacher.

The student keeps the base GGUF's other tensors. Each FFN is trained on the student's own
hidden states to reproduce the teacher's block output, so it also absorbs earlier errors.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import gptq, model, q4k

FFN = ("ffn_gate", "ffn_up", "ffn_down")


class FakeQ4K(torch.nn.Module):
    """Fixed ggml scales and mins, trainable latent position of each weight on the grid."""

    def __init__(self, data, weight):
        super().__init__()
        self.rows, self.cols = weight.shape
        self.fields = [t.cuda() for t in q4k.unpack(data)]
        d, dmin, ls, lm, codes = self.fields
        self.scale, self.low = d * ls, dmin * lm
        w = weight.reshape(-1, 8, 32)
        latent = torch.where(self.scale != 0, (w + self.low) / self.scale, 0.)
        # Start inside the cell chosen by GPTQ, as close to the original weight as possible.
        self.latent = torch.nn.Parameter(latent.clamp(codes - .49, codes + .49).clamp(0, 15))

    def forward(self):
        return self.value(self.latent + (self.codes() - self.latent).detach())

    def codes(self):
        return self.latent.round().clamp(0, 15)

    def value(self, codes):
        return (self.scale * codes - self.low).reshape(self.rows, self.cols)

    def export(self):
        return q4k.pack(*self.fields[:4], self.codes(), self.rows)


def batches(array, rows, size):
    for i in range(0, rows, size):
        yield i, torch.from_numpy(np.array(array[i:i + size])).cuda().float()


def relative_error(y, target):
    return ((y - target).square().sum(-1) / target.square().sum(-1)).mean()


def evaluate(weights, norm, a, t, first):
    total = []
    for i in range(first, len(a), 8):
        x, y = (torch.from_numpy(np.array(z[i:i + 8])).cuda().float() for z in (a, t))
        total.append(relative_error(model.ffn(x, norm, *weights), y).item())
    return float(np.mean(total))


def train_layer(args, i, teacher, base, files, log):
    n, seq = files["ht"].shape[:2]
    first = n - args.val
    tw = teacher.block(i)
    sw = base.block(i, skip=FFN)
    norm = sw["post_attention_norm"]
    grams = [torch.zeros(s, s, device="cuda") for s in (2560, 9216)]
    with torch.no_grad():
        for j, x in batches(files["ht"], n, args.batch):
            files["ht2"][j:j + len(x)] = model.block(tw, x).half().cpu().numpy()
        for j, x in batches(files["hs"], n, args.batch):
            a = model.mixer(sw, x)
            files["a"][j:j + len(x)] = a.half().cpu().numpy()
            if j < first:
                y = model.rms(a, norm).reshape(-1, 2560)
                grams[0].addmm_(y.T, y)
                z = torch.nn.functional.silu(y @ tw["ffn_gate"].T) * (y @ tw["ffn_up"].T)
                grams[1].addmm_(z.T, z)
        del sw
        original = {k: tw[k] for k in FFN}
        del tw
        stats = dict(layer=i, base=evaluate([base.load(f"blk.{i}.{k}.weight") for k in FFN], norm,
                                           files["a"], files["ht2"], first))
        start = time.time()
        data = {k: gptq.quantize(args.lib, original[k], grams[k == "ffn_down"]) for k in FFN}
        stats["gptq_seconds"] = time.time() - start
        del grams
        torch.cuda.empty_cache()
        quant = [FakeQ4K(data[k], original.pop(k)) for k in FFN]
        stats["gptq"] = evaluate([q() for q in quant], norm, files["a"], files["ht2"], first)
        best, best_state = stats["gptq"], [q.codes().byte().cpu() for q in quant]
    if args.steps:
        params = [q.latent for q in quant]
        opt = torch.optim.Adam(params, lr=args.lr, betas=(.9, .99), eps=1e-12)
        rng = np.random.default_rng(i)
        start = time.time()
        for step in range(args.steps):
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1, (step + 1) / 20) * (1 - step / args.steps)
            pick = np.sort(rng.choice(first, args.train_batch, replace=False))
            x, y = (torch.from_numpy(files[k][pick]).cuda().float() for k in ("a", "ht2"))
            with torch.autocast("cuda", torch.float16):
                out = model.ffn(x, norm, *[q() for q in quant])
            loss = relative_error(out.float(), y)
            (loss * 65536).backward()
            if all(torch.isfinite(p.grad).all() for p in params):
                opt.step()
            else:
                stats["skipped"] = stats.get("skipped", 0) + 1
            opt.zero_grad(set_to_none=True)
        stats["train_seconds"] = time.time() - start
        with torch.no_grad():
            stats["qat"] = evaluate([q() for q in quant], norm, files["a"], files["ht2"], first)
            stats["changed_codes"] = float(np.mean([(q.codes().byte().cpu() != b).float().mean()
                                                    for q, b in zip(quant, best_state)]))
            if not stats["qat"] < best:  # keep GPTQ when training does not help held-out sequences
                for q, b in zip(quant, best_state):
                    q.latent.copy_(b.cuda().float())
                stats["kept"] = "gptq"
        del opt
    with torch.no_grad():
        final = [q.value(q.codes()) for q in quant]
        for k, q in zip(FFN, quant):
            np.save(args.out / f"blk.{i}.{k}.weight.npy", q.export())
        for j, x in batches(files["a"], n, args.batch):
            files["hs2"][j:j + len(x)] = model.ffn(x, norm, *final).half().cpu().numpy()
    stats["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(json.dumps(stats), file=log, flush=True)
    print(json.dumps(stats), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "base", "tokens", "lib", "out", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--embedding", type=Path, help="Q4_K bytes from qat.embed, default: base GGUF")
    p.add_argument("--sequences", type=int, default=1536)
    p.add_argument("--val", type=int, default=32)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=5e-3, help="in quantization steps")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--train-batch", type=int, default=8)
    p.add_argument("--layers", type=int, default=32)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    tokens = np.load(args.tokens)[:args.sequences]
    teacher, base = model.Weights(args.teacher), model.Weights(args.base)
    shape = (*tokens.shape, 2560)

    def array(name, mode):
        return np.lib.format.open_memmap(args.work / f"{name}.npy", mode, np.float16, shape)

    done = len(list(args.out.glob("blk.*.ffn_down.weight.npy")))
    if not done:
        ids = torch.from_numpy(tokens.reshape(-1).astype(np.int64))
        embed = teacher.load("token_embd.weight", "cpu", torch.float16)
        array("ht0", "w+")[:] = embed[ids].numpy().reshape(shape)
        if args.embedding:
            data = np.load(args.embedding)
            embed = torch.cat([q4k.decode(*q4k.unpack(data[j:j + 8192])).reshape(-1, 2560).half()
                               for j in range(0, len(data), 8192)])
        else:
            embed = base.load("token_embd.weight", "cpu", torch.float16)
        array("hs0", "w+")[:] = embed[ids].numpy().reshape(shape)
        del embed
    with (args.out / "log.jsonl").open("a") as log:
        for i in range(done, args.layers):
            files = dict(ht=array(f"ht{i}", "r"), hs=array(f"hs{i}", "r"), a=array("a", "w+"),
                         ht2=array(f"ht{i+1}", "w+"), hs2=array(f"hs{i+1}", "w+"))
            train_layer(args, i, teacher, base, files, log)
            del files
            torch.cuda.empty_cache()
            for name in ("ht", "hs"):
                (args.work / f"{name}{i}.npy").unlink()


if __name__ == "__main__":
    main()
