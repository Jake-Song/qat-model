"""Measure Qwen3.5-4B quantizations on one A100 or a local GPU, or run a CPU smoke test."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

from . import metrics, server, weights

REV = "a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("build/bin"))
    parser.add_argument("--out", type=Path, required=True)
    for name in ("bf16", "corpus", "tasks", "official", "unsloth", "candidate"):
        parser.add_argument("--" + name, type=Path, required=name in ("bf16", "corpus", "tasks"))
    parser.add_argument("--methods", nargs="+", choices=("reference", "fp16", "mse"),
                        default=[], help="generate and evaluate Q8_0 candidates using R0 and R2")
    parser.add_argument("--steps", type=int, choices=(16, 64, 256), default=16,
                        help="grid resolution for the mse method")
    parser.add_argument("--extra", nargs="+", default=[], metavar="ID=PATH",
                        help="GGUFs of any precision, e.g. Q4=model-Q4_K_M.gguf")
    parser.add_argument("--local", action="store_true",
                        help="screen on any NVIDIA GPU, R1/R3 optional, not an A100 result")
    parser.add_argument("--r0-gpu-layers", type=int,
                        help="with --local, offload only part of R0 when it exceeds VRAM")
    parser.add_argument("--smoke", action="store_true", help="CPU fixture only, not an A100 result")
    parser.add_argument("--keep-kld", action="store_true")
    parser.add_argument("--reuse-conversions", type=Path,
                        help="use completed R2 and candidate conversions from a trusted run directory")
    parser.add_argument("--reuse-teacher", type=Path,
                        help="reuse completed R0 measurements and retained logits on the same filesystem")
    parser.add_argument("--gpu", type=int, default=0, help="physical nvidia-smi GPU index")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ctx", type=int, default=2048, help="PPL context")
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--probe", type=int, default=128)
    parser.add_argument("--prompt", type=int, default=2048)
    parser.add_argument("--generate", type=int, default=256)
    parser.add_argument("--server-ctx", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("each method can be selected only once")
    args.extra = dict(item.partition("=")[::2] for item in args.extra)
    fixed = {"R0", "R1", "R2", "R3", "C", "reference", "fp16", "mse"}
    if any(not re.fullmatch(r"[\w.-]+", k) or k in fixed or not v for k, v in args.extra.items()):
        parser.error("--extra needs new names as ID=PATH")
    if args.local and args.smoke or args.r0_gpu_layers is not None and not args.local:
        parser.error("--r0-gpu-layers requires --local, which excludes --smoke")
    if not (args.smoke or args.local) and (not args.official or not args.unsloth):
        parser.error("A100 baseline requires --official R1 and --unsloth R3")
    if min(args.threads, args.probe, args.warmups, args.chunks, args.prompt, args.ctx) < 1:
        parser.error("sizes, threads and warmups must be positive")
    if args.ctx % 2 or args.chunks * (args.ctx // 2 - 1) < 100 or args.probe > args.ctx:
        parser.error("even context, >=100 scored tokens and probe <= ctx required")
    if args.prompt > args.ctx * args.chunks or args.server_ctx <= args.prompt + args.generate:
        parser.error("insufficient corpus span or server context")
    if args.generate < 2 or args.repeats < (2 if args.smoke else 10):
        parser.error("need >=2 output tokens and >=10 repeats (2 for smoke)")
    return args


def load_tasks(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    ids = set()
    for row in rows:
        if not row["task"] or not row["prompt"] or row["id"] in ids or row["max_tokens"] < 1:
            raise ValueError(f"Invalid or duplicate task {row['id']}")
        if not row["answer"].strip():
            raise ValueError("Missing answer")
        server.correct(row, "")
        ids.add(row["id"])
    if not rows:
        raise ValueError("No task items")
    return rows


def hardware(args):
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return {"profile": "CPU smoke only"}
    result = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu),
        "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        text=True).strip()
    uuid, name, mem, driver = result.split(", ")
    if not args.local and ("A100" not in name or int(mem) < 79000):
        raise ValueError(f"Expected an A100 80GB, found {result}")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return dict(profile=f"Local screen on {name}" if args.local else "A100 baseline", uuid=uuid, name=name, memory_mib=int(mem), driver=driver)


@contextmanager
def memory_samples(args, path):
    if args.smoke:
        yield
        return
    with path.open("w") as output, subprocess.Popen([
            "nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
            "--format=csv,noheader,nounits", "-lms", "200"], stdout=output) as proc:
        try:
            yield
        finally:
            proc.terminate()


def check_offload(path):
    pairs = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", path.read_text())
    if not pairs or any(a != b or int(a) == 0 for a, b in pairs):
        raise ValueError(f"Full GPU offload unverified, see {path}")


def mean_bits(info):
    return 8 * info["tensor_bytes"] / sum(math.prod(t["shape"]) for t in info["tensors"].values())


def run_cmd(cmd, log, gpu=False):
    with log.open("wb") as f:
        res = subprocess.run(cmd, stdout=f, stderr=f)
    if res.returncode:
        raise RuntimeError(f"Exit {res.returncode}, see {log}")
    if gpu:
        check_offload(log)
    return log.read_text()


def report(out, run):
    rows = ["# " + run["device"]["profile"], "",
            "Single sequence. Throughput in tokens/s. KL against stored reference logits.", "",
            "|ID|PPL|Mean KL|p99.9 KL|Top-1 %|PP|Decode|E2E output|Repeat CV >3%|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, model in run["models"].items():
        q = model["quality"]
        s = model["speed"]
        rows.append(f"|{key}|{q['ppl']:.5f}|{q['mean_kld']:.6g}|{q['p999_kld']:.6g}|"
                    f"{q['top1_pct']:.3f}|{s['prefill_tps']['mean']:.2f}|{s['decode_tps']['mean']:.2f}|"
                    f"{s['e2e_output_tps']['mean']:.2f}|{s['repeat_recommended']}|")
    if run["config"].get("r0_gpu_layers") is not None:
        rows += ["", f"R0 runs with {run['config']['r0_gpu_layers']} GPU layers, so its speed is not comparable."]
    rows += ["", "|ID|Tensor GB|Mean bits|MSE, all weights|Peak device MiB|TTFT p50 (ms)|",
             "|---|---:|---:|---:|---:|---:|"]
    for key, model in run["models"].items():
        mse = f"{model['weights']['aligned']['mse']:.6g}" if "weights" in model else "—"
        rows.append(f"|{key}|{model['tensor_bytes']/1e9:.3f}|{model['mean_bits']:.2f}|{mse}|"
                    f"{model.get('peak_device_mib', '—')}|{model['speed']['first_content_ms']['p50']:.1f}|")
    rows += ["", "|ID|Task|Correct|Total|Accuracy|", "|---|---|---:|---:|---:|"]
    for key, model in run["models"].items():
        for task, v in model["tasks"].items():
            rows.append(f"|{key}|{task}|{v['correct']}|{v['count']}|{v['accuracy']:.2%}|")
    rows += ["", "|ID|Q8 MSE|Q8 NRMSE|Scale match vs R2|Code match vs R2|",
             "|---|---:|---:|---:|---:|"]
    for key, model in run["models"].items():
        if "weights" in model and model["weights"]["q8"]:
            q8 = model["weights"]["q8"]
            match = model.get("vs_R2")
            values = f"{match['scale_match']:.6%}|{match['code_match']:.6%}" if match else "—|—"
            rows.append(f"|{key}|{q8['mse']:.6g}|{q8['nrmse']}|{values}|")
    if run.get("conversions"):
        rows += ["", "|Method|Grid steps|Time (s)|Improved blocks|Changed scales|Changed codes|MSE reduction|",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for key, v in run["conversions"].items():
            gain = 1 - v["candidate_mse"]/v["baseline_mse"] if v["baseline_mse"] else 0
            rows.append(f"|{key}|{v['grid_steps']}|{v['seconds']:.3f}|{v['improved_blocks']}/{v['blocks']}|"
                        f"{v['changed_scales']}|{v['changed_codes']}|{gain:.4%}|")
    (out / "summary.md").write_text("\n".join(rows) + "\n")


def make_candidates(args, run, paths):
    out = args.out
    binary = args.bin / "qat-quantize"
    run["binaries"][binary.name] = weights.digest(binary)
    if shutil.disk_usage(out).free < paths["R2"].stat().st_size * len(args.methods) + run["kld_bytes"]:
        raise OSError("Insufficient space for generated candidates and reference logits")
    for method in args.methods:
        print(f"Generating Q8_0 candidate: {method}", flush=True)
        dest = out / f"{method}-Q8_0.gguf"
        cmd = [binary, paths["R0"], paths["R2"], dest, method, str(args.steps), str(args.threads)]
        write(out / f"{method}-command.json", cmd)
        with (out / f"{method}-convert.log").open("wb") as log:
            stats = json.loads(subprocess.check_output(cmd, stderr=log))
        if dest.stat().st_size != paths["R2"].stat().st_size:
            raise ValueError("Candidate file size changed")
        paths[method] = dest
        run.setdefault("conversions", {})[method] = stats
        write(out / "manifest.json", run)


def measure(args, run):
    out = args.out
    tasks = load_tasks(args.tasks)
    paths = {"R0": args.bf16, "R2": out / "R2-Q8_0.gguf"}
    for tag, p in [("R1", args.official), ("R3", args.unsloth), ("C", args.candidate)]:
        if p:
            paths[tag] = p
    paths.update({tag: Path(p) for tag, p in args.extra.items()})
    for tag, path in paths.items():
        if tag != "R2" and not path.is_file():
            raise FileNotFoundError(path)
    revision = (args.bin / "llama-revision").read_text().strip()
    if revision != REV:
        raise ValueError(f"Expected llama.cpp {REV}, found {revision}")
    run.update(revision=revision, diff=(args.bin / "llama-diff.sha256").read_text().split()[0],
               device=hardware(args), corpus_sha256=weights.digest(args.corpus),
               tasks_sha256=weights.digest(args.tasks), models={})
    for tool in ("llama-quantize", "llama-perplexity", "llama-server", "qat-probe"):
        run.setdefault("binaries", {})[tool] = weights.digest(args.bin / tool)
    write(out / "manifest.json", run)

    meta, ref = weights.inspect(paths["R0"])
    if "BF16" not in meta["types"] or set(meta["types"]) - {"F32", "F16", "BF16"}:
        raise ValueError("R0 must be a high-precision BF16 reference")
    if not args.smoke and (meta["architecture"], meta["width"], meta["layers"]) != ("qwen35", 2560, 32):
        raise ValueError("Expected Qwen3.5-4B")
    cache = out / "teacher.kld"
    size = metrics.kld_size(args.ctx, args.chunks, meta["vocab"])
    run["kld_bytes"] = size
    if shutil.disk_usage(out).free < size + (0 if args.reuse_conversions else meta["tensor_bytes"]):
        raise OSError(f"Insufficient scratch space, teacher alone requires {size} bytes")
    quantize = [args.bin / "llama-quantize", paths["R0"], paths["R2"], "Q8_0", str(args.threads)]
    if args.reuse_conversions:
        previous = args.reuse_conversions
        prior = json.loads((previous / "manifest.json").read_text())
        source = json.loads((previous / "R0/gguf.json").read_text())
        if args.methods:
            run["binaries"]["qat-quantize"] = weights.digest(args.bin / "qat-quantize")
        if (source["files"] != meta["files"] or prior["revision"] != revision or
                prior["diff"] != run["diff"] or prior["binaries"] != run["binaries"]):
            raise ValueError("Source or binary mismatch in reused conversions")
        paths["R2"] = previous / "R2-Q8_0.gguf"
        for method in args.methods:
            stats = prior["conversions"][method]
            paths[method] = previous / f"{method}-Q8_0.gguf"
            if (stats["method"] != method or (method == "mse" and stats["grid_steps"] != args.steps)
                    or paths[method].stat().st_size != paths["R2"].stat().st_size):
                raise ValueError(f"Cannot reuse {method}")
            run.setdefault("conversions", {})[method] = stats
        print(f"Reusing conversions from {previous}", flush=True)
        write(out / "manifest.json", run)
    else:
        print("Generating R2 from R0", flush=True)
        write(out / "quantize.json", quantize)
        run_cmd(quantize, out / "quantize.log")
        if args.methods:
            make_candidates(args, run, paths)
    reference_ids = {}
    controls = {}
    if args.reuse_teacher:
        previous = args.reuse_teacher
        prior = json.loads((previous / "manifest.json").read_text())
        config = json.loads(json.dumps(vars(args), default=str))
        if (any(prior[k] != run[k] for k in ("revision", "diff", "device", "binaries",
                                             "corpus_sha256", "tasks_sha256")) or
                any(prior["config"].get(k) != v for k, v in config.items()
                    if k not in ("out", "reuse_teacher", "keep_kld", "extra")) or
                json.loads((previous / "R0/gguf.json").read_text())["files"] != meta["files"]):
            raise ValueError("Incompatible teacher run")
        ids = metrics.read_ids(previous / "teacher.kld", args.ctx, args.chunks, meta["vocab"])
        prompt = ids[:args.prompt].tolist()
        reference_ids = json.loads((previous / "task-token-ids.json").read_text())
        controls["R0"] = [json.loads(row) for row in (previous / "R0/answers.jsonl").read_text().splitlines()]
        if ([row["id"] for row in controls["R0"]] != [row["id"] for row in tasks] or
                set(reference_ids) != {row["id"] for row in tasks}):
            raise ValueError("Incomplete teacher task results or non-string task IDs")
        run["models"]["R0"] = prior["models"]["R0"]
        run["scored_tokens"] = prior["scored_tokens"]
        os.link(previous / "teacher.kld", cache)
        shutil.copytree(previous / "R0", out / "R0")
        write(out / "prompt.json", prompt)
        write(out / "task-token-ids.json", reference_ids)
        write(out / "manifest.json", run)
        del paths["R0"]
    for tag, path in paths.items():
        print(f"{tag}: auditing {path}", flush=True)
        folder = out / tag
        folder.mkdir()
        info, tensors = (meta, ref) if tag == "R0" else weights.inspect(path)
        write(folder / "gguf.json", info)
        weights.check_compatible(meta, info)
        result = {"template_match": info["template"] == meta["template"],
                  "tensor_bytes": info["tensor_bytes"], "mean_bits": mean_bits(info)}
        if tag != "R0":
            extra = tag in args.extra
            if not extra and "Q8_0" not in info["types"]:
                raise ValueError(f"{tag} has no Q8_0 weights")
            stats = weights.weight_errors(ref, tensors, args.threads)
            if extra and (stats["missing"] or stats["extra"]):
                raise ValueError(f"{tag} tensor inventory differs from R0")
            if not extra and not stats["q8"]:
                raise ValueError(f"{tag} has no aligned Q8_0 weights")
            write(folder / "weights.json", stats)
            result["weights"] = {k: v for k, v in stats.items() if k != "by_tensor"}
            if tag == "R2":
                local = tensors
                r2_hash = info["files"][0]["sha256"]
                if stats["missing"] or stats["extra"]:
                    raise ValueError("R2 tensor inventory differs from R0")
            elif not extra:
                result["vs_R2"] = weights.bit_match(local, tensors)
                if (tag == "C" or tag in args.methods) and (
                        result["vs_R2"]["different_type_or_missing"] or stats["missing"] or stats["extra"]):
                    raise ValueError("Candidate changed the Q8_0 storage budget")
                if tag == "reference" and info["files"][0]["sha256"] != r2_hash:
                    raise ValueError("Reproduced GGUF differs from R2")
                if tag in args.methods:
                    v = run["conversions"][tag]
                    if not math.isclose(v["candidate_mse"], stats["q8"]["mse"], rel_tol=1e-8):
                        raise ValueError("Native MSE disagrees with independent GGUF decoding")
        partial = tag == "R0" and args.r0_gpu_layers is not None
        ngl = "0" if args.smoke else str(args.r0_gpu_layers) if partial else "999"
        full = not args.smoke and not partial
        common = ["-m", path, "-ngl", ngl, "-t", str(args.threads), "-fa", "on", "-fit", "off", "-lv", "4",
                  "-ctk", "f16", "-ctv", "f16"]
        ppl = [args.bin / "llama-perplexity", *common, "-c", str(args.ctx), "-b", str(args.ctx),
               "-ub", str(min(args.ctx, 512)), "--chunks", str(args.chunks), "-f", args.corpus,
               "--kl-divergence-base", cache]
        commands = {}
        if tag == "R0":
            commands["teacher"] = ppl
            text = run_cmd(ppl, folder / "teacher.log", full)
            raw = re.search(r"Final estimate: PPL = (\S+)", text)
            if not raw or not math.isfinite(float(raw[1])):
                raise ValueError("Missing teacher PPL, check corpus length")
            result["teacher_ppl"] = float(raw[1])
            ids = metrics.read_ids(cache, args.ctx, args.chunks, meta["vocab"])
            prompt = ids[:args.prompt].tolist()
            write(out / "prompt.json", prompt)
            run["scored_tokens"] = args.chunks * (args.ctx // 2 - 1)
        print(f"{tag}: perplexity, KL and layer probe", flush=True)
        commands["quality"] = ppl + ["--kl-divergence"]
        result["quality"] = metrics.parse_kl(run_cmd(commands["quality"], folder / "kl.log", full))
        layers = folder / "layers"
        layers.mkdir()
        commands["probe"] = [args.bin / "qat-probe", path, cache, layers, str(args.probe),
                             ngl, str(args.threads)]
        run_cmd(commands["probe"], folder / "probe.log", full)
        result["layers"] = metrics.layer_stats(out / "R0/layers", layers, args.probe,
                                                meta["layers"], meta["width"])
        print(f"{tag}: fixed-length generation and task scoring", flush=True)
        commands["server"] = [args.bin / "llama-server", *common, "-c", str(args.server_ctx)]
        log = folder / "server.log"
        vram = folder / "device-mib.txt"
        with memory_samples(args, vram), server.server(commands["server"], log) as port:
            write(folder / "commands.json", commands)
            result.update(server.evaluate(port, prompt, args, tasks, reference_ids, folder))
        if full:
            check_offload(log)
        if not args.smoke:
            result["peak_device_mib"] = max(map(int, vram.read_text().split()))
        with (folder / "answers.jsonl").open() as f:
            current = [{k: row[k] for k in ("id", "task", "correct")} for row in map(json.loads, f)]
        result["paired_tasks"] = {k: metrics.task_deltas(base, current) for k, base in controls.items()}
        if tag in ("R0", "R2", "R1"):
            controls[tag] = current
        if tag == "R0":
            write(out / "task-token-ids.json", reference_ids)
        run["models"][tag] = result
        write(out / "manifest.json", run)
        report(out, run)
    write(out / "task-token-ids.json", reference_ids)
    if not args.keep_kld:
        cache.unlink()
    run["status"] = "smoke_complete" if args.smoke else "local_measured" if args.local else "baseline_measured"


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = dict(status="running", config=vars(args), cwd=str(Path.cwd()))
    try:
        measure(args, run)
    except BaseException as error:
        run.update(status="failed", error=str(error))
        raise
    finally:
        write(args.out / "manifest.json", run)
    print((args.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
