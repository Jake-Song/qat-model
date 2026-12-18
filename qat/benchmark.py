"""Paired batch-one Qwen3.5 benchmarks for GGUFs on the native CUDA runner."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import subprocess

import gguf
from gguf.vocab import bytes_to_unicode
import numpy as np

from qbench import metrics, server, weights


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def inventory(path):
    reader = gguf.GGUFReader(path)
    types = Counter(t.tensor_type.name for t in reader.tensors)
    return dict(path=str(path), sha256=weights.digest(path), size=path.stat().st_size,
                tensor_bytes=sum(t.n_bytes for t in reader.tensors),
                parameters=sum(int(t.n_elements) for t in reader.tensors), types=dict(types),
                tokenizer=weights.field_hash(reader, "tokenizer.ggml."))


def run(args, name, *options, log):
    if args.min_free_mib:
        free = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], text=True)
        if int(free) < args.min_free_mib:
            raise RuntimeError(f"GPU has only {free.strip()} MiB free before loading {name}")
    cmd = [args.runner, args.models[name], *map(str, options)]
    with (args.out / "commands.jsonl").open("a") as record:
        print(json.dumps(list(map(str, cmd))), file=record)
    with (args.out / (log + ".log")).open("w") as err:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err, text=True, check=True).stdout


def speed(args):
    samples, warmups = {}, {}
    total = args.warmups + args.repeats
    for name in args.models:
        output = run(args, name, "--bench", args.kld, "--prompt", args.prompt, "--generate",
                     args.generate, "--repeats", total, log=name + "-bench")
        rows = [json.loads(line) for line in output.splitlines()]
        for s in rows:
            if s["prompt_tokens"] != args.prompt or s["generated"] != args.generate:
                raise ValueError(f"{name} incomplete benchmark")
        if len(rows) != total:
            raise ValueError(f"{name} incomplete repeats")
        warmups[name], samples[name] = rows[:args.warmups], rows[args.warmups:]
        if args.warmups:
            write(args.out / "warmups.json", warmups)
        print(name, [s["decode_tok_s"] for s in samples[name]], "tok/s", flush=True)
        write(args.out / "samples.json", samples)
    result = {}
    for name, rows in samples.items():
        tps = np.array([s["decode_tok_s"] for s in rows])
        result[name] = dict(mean_tok_s=tps.mean(), median_tok_s=np.median(tps),
                            cv_pct=100 * tps.std(ddof=1) / tps.mean(),
                            median_p99_ms=np.median([s["decode_p99_ms"] for s in rows]),
                            device_buffer_bytes=rows[0]["device_buffer_bytes"])
    return result


def quality(args):
    with args.kld.open("rb") as f:
        _, ctx, vocab, count = struct.unpack("<8siii", f.read(20))
    metrics.read_ids(args.kld, ctx, count, vocab)
    chunks = args.chunks or count
    if not 0 < chunks <= count:
        raise ValueError("chunk count exceeds teacher data")
    result = {}
    for name in args.models:
        path = args.out / (name + ".f32")
        output = run(args, name, "--kl", args.kld, "--chunks", chunks, "--out", path, log=name + "-kl")
        stats = json.loads(output)
        kl = np.fromfile(path, np.float32).reshape(chunks, ctx - ctx // 2 - 1)
        if stats["tokens"] != kl.size or not np.isfinite(kl).all():
            raise ValueError(f"{name} incomplete KL")
        stats["chunk_mean_kld"] = kl.mean(axis=1, dtype=np.float64).tolist()
        result[name] = stats
        print(name, f"KL {stats['mean_kld']} PPL {stats['ppl']} top1 {stats['top1_pct']}%", flush=True)
        write(args.out / "quality.json", result)
    return result


def decode(ids, tokens, stop):
    """Decode Qwen's byte-level BPE up to EOS for the same choice grader as qbench."""
    inverse = {c: b for b, c in bytes_to_unicode().items()}
    data = bytearray()
    for i in ids:
        if i in stop:
            break
        for c in tokens[i]:
            if c in inverse:
                data.append(inverse[c])
            else:
                data.extend(c.encode())
    return data.decode(errors="replace")


def valid_choice(row, text):
    """A letter outside the options in a qbench.devset prompt is not a valid choice."""
    options = re.findall(r"^([A-Z])\. ", row["prompt"], re.MULTILINE)
    return server.choice_letter(text) in options


def tasks(args):
    reader = gguf.GGUFReader(next(iter(args.models.values())))
    if reader.get_field("tokenizer.ggml.model").contents() != "gpt2":
        raise ValueError("expected Qwen byte-level BPE")
    tokens = reader.get_field("tokenizer.ggml.tokens").contents()
    stop = {reader.get_field("tokenizer.ggml.eos_token_id").contents(), tokens.index("<|endoftext|>")}
    del reader
    rows = [json.loads(line) for line in args.tasks.read_text().splitlines()]
    frozen = json.loads(args.ids.read_text())
    if not rows or len(rows) != len(frozen) or set(frozen) != {r["id"] for r in rows}:
        raise ValueError("task and frozen ID files must match")
    if args.per_task:
        rng = np.random.default_rng(0)
        selected = []
        for task in sorted({r["task"] for r in rows}):
            group = [r for r in rows if r["task"] == task]
            selected.extend(rng.choice(group, args.per_task, replace=False).tolist())
        rows = selected
    prompts = args.out / "prompts.txt"
    prompts.write_text("".join(" ".join(map(str, frozen[r["id"]])) + "\n" for r in rows))
    length = max(r["max_tokens"] for r in rows)
    result, reference = {}, None
    for name in args.models:
        output = run(args, name, "--prompts", prompts, "--generate", length, log=name + "-tasks")
        answers = []
        for row, line in zip(rows, output.splitlines(), strict=True):
            ids = json.loads(line)
            if len(ids) != length or not all(0 <= i < len(tokens) for i in ids):
                raise ValueError("invalid output IDs")
            text = decode(ids[:row["max_tokens"]], tokens, stop)
            answer = dict(task=row["task"], id=row["id"], ids=ids, text=text, correct=server.correct(row, text))
            if row["mode"] == "choice":
                answer["valid_choice"] = valid_choice(row, text)
            answers.append(answer)
        write(args.out / (name + "-answers.json"), answers)
        reference = reference or answers
        scores = {}
        for task in sorted({r["task"] for r in rows}):
            items = [a["correct"] for a in answers if a["task"] == task]
            scores[task] = dict(correct=sum(items), count=len(items))
            valid = [a["valid_choice"] for a in answers if a["task"] == task and "valid_choice" in a]
            if len(valid) == len(items):
                scores[task]["valid_choice"] = sum(valid)
        result[name] = dict(scores=scores, paired=metrics.task_deltas(reference, answers))
        print(name, scores, flush=True)
        write(args.out / "tasks.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("speed", "quality", "tasks", "screen"))
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kld", type=Path, help="BF16 teacher file for speed and quality")
    p.add_argument("--tasks", type=Path, help="JSONL used to create qbench token IDs")
    p.add_argument("--ids", type=Path, help="qbench task-token-ids.json")
    p.add_argument("--per-task", type=int, help="subsample this many questions per task with seed 0")
    p.add_argument("--min-free-mib", type=int, default=0, help="minimum free GPU memory before each load")
    p.add_argument("--chunks", type=int)
    p.add_argument("--prompt", type=int, default=2048)
    p.add_argument("--generate", type=int, default=256)
    p.add_argument("--warmups", type=int, default=0, help="full untimed requests per model")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("models", nargs="+", metavar="NAME=GGUF")
    args = p.parse_args()
    if bool(args.ids) != bool(args.tasks) or (args.mode == "tasks" and not args.ids):
        p.error("tasks requires --ids and --tasks")
    if args.mode != "tasks" and not args.kld:
        p.error("provide --kld")
    if (args.chunks is not None and args.chunks < 1) or (args.per_task is not None and args.per_task < 1):
        p.error("expected positive chunk and task counts")
    if args.warmups < 0 or args.repeats < 2 or min(args.prompt, args.generate) < 1:
        p.error("expected positive lengths and at least two repeats")
    models = {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        if not path or not re.fullmatch("[a-zA-Z0-9_-]+", name) or name in models:
            p.error("expected distinct NAME=GGUF arguments")
        models[name] = Path(path)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "models"}
    args.models = models
    files = {}
    for name, path in models.items():
        print(f"Checking {name}: {path}", flush=True)
        files[name] = inventory(path)
    if len({f["tokenizer"] for f in files.values()}) != 1:
        raise ValueError("mismatched tokenizer")
    inputs = {k: weights.digest(path) for k, path in vars(args).items()
              if isinstance(path, Path) and k != "out"}
    write(args.out / "manifest.json", dict(settings=settings, models=files, sha256=inputs))
    if args.mode == "screen":
        result = dict(speed=speed(args), quality=quality(args))
        if args.tasks:
            result["tasks"] = tasks(args)
    else:
        result = {"speed": speed, "quality": quality, "tasks": tasks}[args.mode](args)
    write(args.out / "result.json", result)


if __name__ == "__main__":
    main()
