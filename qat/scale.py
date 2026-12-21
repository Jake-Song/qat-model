"""Train only the scales and F32 tensors of Ternary Bonsai 2 4B against BF16 logits.

The trits never change, so an exported model has the same PTQ1_0 size, layout and kernels.
"""
import argparse
import json
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

from . import model
from .bonsai import PrismHeader, hadamard

PTQ1, GROUP, BYTES = 143, 128, 28


def signs(reader):
    """Input signs by width, after checking the only rotation layout this module implements."""
    meta = {k: reader.get_field("prism.hadamard." + k).contents() for k in (
        "tied_output", "version", "gdn_v_grouped", "block_size", "transform", "sign_mode", "axis",
        "inverse_weight_names", "weight_names", "sign_widths", "sign_values")}
    if not (meta["tied_output"] and meta["version"] == 2 and meta["gdn_v_grouped"]
            and meta["block_size"] == 512 and meta["transform"] == "normalized-sylvester-walsh-hadamard"
            and meta["sign_mode"] == "explicit" and meta["axis"] == "input-last-dimension"
            and meta["inverse_weight_names"] == ["token_embd.weight"]):
        raise ValueError("expected Ternary Bonsai 2 4B")
    ternary = {n for n, (_, kind, _) in reader.entries.items() if kind == PTQ1}
    if ternary != set(meta["weight_names"] + meta["inverse_weight_names"]):
        raise ValueError("inconsistent rotated tensor inventory")
    values = np.array(meta["sign_values"], np.float32)
    return dict(zip(meta["sign_widths"], np.split(values, np.cumsum(meta["sign_widths"])[:-1]), strict=True))


def unpack(raw):
    """bonsai.unpack_ptq1 in torch. The uint8 products wrap on purpose."""
    return torch.cat([((raw[:, a:b] * 3 ** k).int() * 3 >> 8).byte()
                      for a, b, n in ((0, 16, 5), (16, 24, 5), (24, 26, 4)) for k in range(n)], 1)


class TernaryLinear(torch.autograd.Function):
    """y = x W^T with W = trits * scale. Only the scale and the input receive gradients."""

    @staticmethod
    def forward(ctx, x, scale, packed, lut):
        w = weight(packed, scale, lut)
        ctx.save_for_backward(x, scale, packed)
        ctx.lut = lut
        return (x.half() @ w.T).float()

    @staticmethod
    def backward(ctx, g):
        x, scale, packed = ctx.saved_tensors
        # Peak-normalize so FP16 matmuls neither overflow nor flush small gradients.
        peak = g.abs().amax().clamp_min(1e-30)
        w = weight(packed, scale, ctx.lut)
        gx = ((g / peak).half() @ w).float() * peak
        del w
        dw = g.reshape(-1, g.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        trits = ctx.lut[packed.int()].view(*scale.shape, GROUP)
        return gx, (dw.view(*scale.shape, GROUP) * trits).sum(-1), None, None


def weight(packed, scale, lut):
    return (lut[packed.int()].view(*scale.shape, GROUP) * scale[..., None].half()).view(len(scale), -1)


class Student:
    def __init__(self, path, device="cuda"):
        self.path, self.reader = path, PrismHeader(path)
        self.signs = {n: torch.from_numpy(s).to(device) for n, s in signs(self.reader).items()}
        self.h = torch.from_numpy(hadamard(512)).to(device)
        shifts = np.arange(0, 8, 2)
        self.lut = torch.from_numpy(((np.arange(256)[:, None] >> shifts) & 3).astype(np.float16) - 1).to(device).half()
        self.packed, self.base, self.theta, self.unit = {}, {}, {}, {}
        for name, (shape, kind, offset) in self.reader.entries.items():
            if kind == PTQ1:
                cols, rows = shape
                n = rows * cols // GROUP
                raw = self.reader.data[offset:offset + n * BYTES].reshape(n, BYTES)
                codes = torch.empty(n, GROUP // 4, dtype=torch.uint8, device=device)
                for i in range(0, n, 1 << 20):
                    q = unpack(torch.from_numpy(raw[i:i + (1 << 20)].copy()).to(device))
                    if q.max() > 2:
                        raise ValueError(name)
                    q = q.view(-1, GROUP // 4, 4)
                    codes[i:i + len(q)] = q[..., 0] | q[..., 1] << 2 | q[..., 2] << 4 | q[..., 3] << 6
                self.packed[name] = codes.view(rows, cols // 4)
                x = raw[:, 26:].copy().view(np.float16).astype(np.float32).reshape(rows, cols // GROUP)
                x = torch.from_numpy(x).to(device)
                if not (x > 0).all():
                    raise ValueError(f"nonpositive scale in {name}")
                unit = x
            elif kind == 0:
                size = int(np.prod(shape))
                x = self.reader.data[offset:offset + 4 * size].copy().view(np.float32).reshape(shape[::-1])
                x = torch.from_numpy(x).to(device)
                unit = x.square().mean().sqrt()
            else:
                raise ValueError(f"unexpected type {kind} for {name}")
            # Every parameter is base + unit * theta, so one learning rate means one relative step.
            self.base[name], self.unit[name] = x, unit
            self.theta[name] = torch.zeros_like(x, requires_grad=True)
        self.layers = self.reader.get_field("qwen35.block_count").contents()

    def value(self, name):
        x = self.base[name] + self.unit[name] * self.theta[name]
        return x.clamp_min(1e-7) if name in self.packed else x

    def rotate(self, x, grouped=False):
        if grouped:  # ssm_out was trained on value heads in key-group order
            x = x.unflatten(-1, (2, 16, 128)).transpose(-3, -2).flatten(-3)
        x = x * self.signs[x.shape[-1]]
        return (x.unflatten(-1, (-1, 512)) @ self.h).flatten(-2)

    def linear(self, name, x):
        return TernaryLinear.apply(self.rotate(x, name.endswith("ssm_out.weight")), self.value(name),
                                   self.packed[name], self.lut)

    def embed(self, ids):
        name = "token_embd.weight"
        s = self.value(name)[ids]
        z = (self.lut[self.packed[name][ids].int()].float().view(*s.shape, GROUP) * s[..., None]).flatten(-2)
        return (z.unflatten(-1, (-1, 512)) @ self.h).flatten(-2) * self.signs[2560]

    def block(self, i, x):
        prefix = f"blk.{i}."
        names = [n for n in self.base if n.startswith(prefix)]
        w = {n[len(prefix):].removesuffix(".weight"): (n if n in self.packed else self.value(n)) for n in names}
        return model.block(w, x, self.linear)

    def norm(self, x):
        return model.rms(x, self.value("output_norm.weight"))


class Head(torch.autograd.Function):
    """Tied logits in vocabulary slices, never holding the dense 636M-weight table."""
    ROWS = 16384

    @staticmethod
    def forward(ctx, x, scale, packed, lut):
        ctx.save_for_backward(x, scale, packed)
        ctx.lut = lut
        out = torch.empty(len(x), len(scale), device=x.device)
        for r in range(0, len(scale), Head.ROWS):
            s = slice(r, r + Head.ROWS)
            out[:, s] = x.half() @ weight(packed[s], scale[s], lut).T
        return out

    @staticmethod
    def backward(ctx, g):
        x, scale, packed = ctx.saved_tensors
        gx, gs = torch.zeros_like(x), torch.empty_like(scale)
        peak = g.abs().amax().clamp_min(1e-30)
        for r in range(0, len(scale), Head.ROWS):
            s = slice(r, r + Head.ROWS)
            gx += ((g[:, s] / peak).half() @ weight(packed[s], scale[s], ctx.lut)).float()
            trits = ctx.lut[packed[s].int()].view(-1, scale.shape[1], GROUP)
            gs[s] = ((g[:, s].T @ x).view(trits.shape) * trits).sum(-1)
        return gx * peak, gs, None, None


def logits(student, x):
    name = "token_embd.weight"
    return Head.apply(student.rotate(x), student.value(name), student.packed[name], student.lut)


def divergence(z, target):
    """KL(teacher || student) over the full vocabulary."""
    p = target.log_softmax(-1)
    return (p.exp() * (p - z.log_softmax(-1))).sum(-1)


def embedding(weights, device="cuda", rows=16384):
    """BF16 table as FP16, converted in slices to keep host memory small."""
    data = weights.tensors["token_embd.weight"].data
    out = torch.empty(len(data), data.shape[1] // 2, dtype=torch.float16, device=device)
    for r in range(0, len(data), rows):
        out[r:r + rows] = torch.from_numpy(np.array(data[r:r + rows])).cuda().view(torch.bfloat16).half()
    return out


@torch.no_grad()
def teacher_logits(h, table, rows=16384):
    """FP16 logits. The table stays in host memory and visits the GPU in slices."""
    out = torch.empty(len(h), len(table), dtype=torch.float16, device="cuda")
    for r in range(0, len(table), rows):
        out[:, r:r + rows] = h @ table[r:r + rows].cuda().T
    return out


@torch.no_grad()
def teacher_targets(path, tokens, out, batch=4):
    """Final normalized BF16 hidden states, one layer at a time. The tied head turns them into logits."""
    w = model.Weights(path)
    table = embedding(w)
    ids = torch.from_numpy(tokens).long()
    # On disk: hundreds of windows take gigabytes, and this machine has 8 GB of RAM.
    h = np.lib.format.open_memmap(out, "w+", np.float16, (*tokens.shape, table.shape[1]))
    read = lambda i: torch.from_numpy(np.array(h[i:i + batch])).cuda().float()
    for i in range(0, len(ids), batch):
        h[i:i + batch] = table[ids[i:i + batch].cuda()].cpu().numpy()
    del table
    project = lambda weight, x: (x.half() @ weight.T).float()
    for layer in range(w.layers):
        b = {k: v.half() if v.ndim == 2 and not k.startswith("ssm_") or k == "ssm_out" else v
             for k, v in w.block(layer).items()}
        for i in range(0, len(ids), batch):
            y = model.block(b, read(i), project).half()
            if not torch.isfinite(y).all():
                raise ValueError(f"teacher overflow at layer {layer}")
            h[i:i + batch] = y.cpu().numpy()
        h.flush()
        print("teacher layer", layer, "host peak GiB",
              round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), flush=True)
    norm = w.load("output_norm.weight")
    for i in range(0, len(ids), batch):
        h[i:i + batch] = model.rms(read(i), norm).half().cpu().numpy()
    h.flush()


def positions(weight, step, count):
    """Per sequence: every emphasized position (weight > 1), then random ones with weight 1."""
    rng = np.random.default_rng(step)
    out = []
    for w in weight:
        first = np.flatnonzero(w > 1)
        rest = rng.permutation(np.flatnonzero(w == 1))
        out.append(np.sort(np.concatenate([rng.permutation(first), rest])[:count]))
    return np.stack(out)


@torch.no_grad()
def evaluate(student, table, data, batch=2, stride=4):
    """Mean KL by text kind on a fixed grid, plus KL and top-1 agreement at the emphasized positions."""
    ans = {}
    for i in range(0, len(data["ids"]), batch):
        x = student.embed(torch.from_numpy(data["ids"][i:i + batch].copy()).cuda().long())
        for layer in range(student.layers):
            x = student.block(layer, x)
        x = student.norm(x)
        for j, a in enumerate(x, i):
            w = data["weight"][j]
            grid = np.flatnonzero((w > 1) | ((w > 0) & (np.arange(len(w)) % stride == 0)))
            full = teacher_logits(torch.from_numpy(data["h"][j][grid]).cuda(), table)
            for k in range(0, len(grid), 128):
                part, t = grid[k:k + 128], full[k:k + 128]
                z = logits(student, a[torch.from_numpy(part).cuda()])
                kl, same = divergence(z, t.float()).cpu().numpy(), (z.argmax(-1) == t.argmax(-1)).cpu().numpy()
                for q, v, m in zip(part, kl, same):
                    ans.setdefault("answer" if w[q] > 1 else str(data["kind"][j]), []).append((v, m))
    return {k: dict(kl=float(np.mean([v[0] for v in r])), top1=float(np.mean([v[1] for v in r])), n=len(r))
            for k, r in sorted(ans.items())}


def train_step(student, table, data, pick, where):
    """where: [batch, count] scored positions."""
    ids = torch.from_numpy(data["ids"][pick]).cuda()
    target = torch.from_numpy(np.take_along_axis(data["h"][pick], where[..., None], 1)).cuda().flatten(0, 1)
    w = torch.from_numpy(np.take_along_axis(data["weight"][pick], where, 1)).cuda().float().flatten()
    with torch.no_grad():
        inputs = [student.embed(ids.long())]
        for layer in range(student.layers):
            inputs.append(student.block(layer, inputs[-1]))
    h = inputs.pop().requires_grad_()
    x = student.norm(h).gather(1, torch.from_numpy(where).cuda()[..., None].expand(-1, -1, h.shape[-1])).flatten(0, 1)
    leaf = x.detach().requires_grad_()
    target = teacher_logits(target, table)
    loss = 0.
    for i in range(0, len(leaf), 128):
        s = slice(i, i + 128)
        part = (divergence(logits(student, leaf[s]), target[s].float()) * w[s]).sum() / w.sum()
        part.backward()
        loss += part.item()
    del target
    x.backward(leaf.grad)
    g = h.grad
    # Recompute one block and one sequence at a time. The delta-net solve keeps several
    # [heads, T, T] matrices for its backward pass, too many for 8 GB with longer batches.
    for layer in reversed(range(student.layers)):
        h = inputs.pop()
        out = []
        for a, b in zip(h.split(1), g.split(1)):
            a = a.detach().requires_grad_()
            student.block(layer, a).backward(b)
            out.append(a.grad)
        g = torch.cat(out)
    student.embed(ids.long()).backward(g)
    return loss


def export(student, out):
    """Copy the official file and overwrite scales and F32 values in place."""
    if out.exists():
        raise FileExistsError(out)
    part = out.with_suffix(".part")
    shutil.copyfile(student.path, part)
    data = np.memmap(part, np.uint8, "r+")
    with torch.no_grad():
        for name, (_, kind, offset) in student.reader.entries.items():
            x = student.value(name).float().cpu().numpy()
            if not np.isfinite(x).all():
                raise ValueError(name)
            if kind == PTQ1:
                d = x.astype(np.float16).reshape(-1, 1)
                if (d <= 0).any():
                    raise ValueError(f"scale underflow in {name}")
                data[offset:offset + len(d) * BYTES].reshape(-1, BYTES)[:, 26:] = d.view(np.uint8)
            else:
                data[offset:offset + x.nbytes] = np.ascontiguousarray(x).view(np.uint8).reshape(-1)
    data.flush()
    part.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["teacher", "train"])
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--student", type=Path)
    p.add_argument("--data", type=Path, required=True,
                   help="directory with ids, weight and kind .npy; teacher adds h.npy")
    p.add_argument("--out", type=Path)
    p.add_argument("--val", type=int, default=32, help="last sequences, never trained on")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--start", type=int, default=0, help="resume the schedule here, with --student set to that checkpoint")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--score", type=int, default=256, help="scored positions per sequence")
    p.add_argument("--lr", type=float, default=1e-3, help="relative step per update")
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--save-every", type=int, default=20, help="checkpoints to resume an interrupted run")
    p.add_argument("--memory", type=float, default=.85, help="fraction of GPU memory PyTorch may hold")
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.memory)  # WSL otherwise spills to host memory and stalls
    data = {k: np.load(args.data / f"{k}.npy", mmap_mode="r") for k in ("ids", "weight", "kind")}
    if args.command == "teacher":
        teacher_targets(args.teacher, np.array(data["ids"]), args.data / "h.part.npy")
        (args.data / "h.part.npy").rename(args.data / "h.npy")
        return
    data["h"] = np.load(args.data / "h.npy", mmap_mode="r")
    n = len(data["ids"]) - args.val
    val = {k: v[n:] for k, v in data.items()}
    args.out.mkdir(parents=True)
    student = Student(args.student)
    table = embedding(model.Weights(args.teacher), "cpu")
    params = list(student.theta.values())
    opt = torch.optim.Adam(params, lr=args.lr, betas=(.9, .99), eps=1e-12)
    order = np.random.default_rng(0).permutation(n)
    with (args.out / "log.jsonl").open("w") as log:
        def report(**row):
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=log, flush=True)
        report(step=args.start, val=evaluate(student, table, val), parameters=sum(t.numel() for t in params))
        start = time.time()
        for step in range(args.start, args.steps):
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1, (step + 1 - args.start) / 10) * (1 - step / args.steps)
            pick = np.sort(order[np.arange(step * args.batch, (step + 1) * args.batch) % n])
            loss = train_step(student, table, data, pick, positions(data["weight"][pick], step, args.score))
            if not all(torch.isfinite(t.grad).all() for t in params):
                raise FloatingPointError(f"non-finite gradient at step {step}")
            opt.step()
            opt.zero_grad(set_to_none=True)
            row = dict(step=step + 1, loss=loss, seconds=round(time.time() - start, 1),
                       gib=[round(f() / 2**30, 2) for f in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)])
            if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
                row["val"] = evaluate(student, table, val)
            if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
                export(student, args.out / f"step{step + 1}-PTQ1_0.gguf")
            report(**row)
    print("peak GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    main()
