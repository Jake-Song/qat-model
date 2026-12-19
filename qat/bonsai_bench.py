"""Run llama.cpp on one GGUF against an existing qbench BF16 screen and its KLD file."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from qbench import metrics, server, weights
from qbench.__main__ import check_offload, load_tasks, run_cmd, write
from .benchmark import valid_choice
from .compare import chunk_kl


def thinking_pairs(port, tasks, frozen, out, limit=3072):
    """Repeat the old 16+16 choice screen with and without a thinking prefix."""
    def post(endpoint, **params):
        with server.post(port, endpoint, params) as response:
            return json.load(response)

    def tokens(text):
        return post("/tokenize", content=text, add_special=True, parse_special=True)["tokens"]

    rng = np.random.default_rng(0)
    rows = []
    for task in sorted({r["task"] for r in tasks}):
        rows.extend(rng.choice([r for r in tasks if r["task"] == task], 16, replace=False).tolist())
    close, = post("/tokenize", content="</think>", add_special=False, parse_special=True)["tokens"]
    records = []
    suffix = "<think>\n\n</think>\n\n"
    with (out / "pairs.jsonl").open("w") as log:
        for i, row in enumerate(rows):
            prompt = row["prompt"]
            if not prompt.endswith(suffix) or tokens(prompt) != frozen[row["id"]]:
                raise ValueError("expected the frozen non-thinking Qwen prompt")
            for enabled in (False, True):
                ids = tokens(prompt.removesuffix(suffix) + "<think>\n") if enabled else frozen[row["id"]]
                reply = post("/completion", prompt=ids, n_predict=limit, temperature=0, seed=42,
                             stream=False, cache_prompt=False, ignore_eos=False, return_tokens=True)
                t, generated = reply["timings"], reply["tokens"]
                if (reply.get("truncated") or t["cache_n"] or t["prompt_n"] != len(ids)
                        or not generated or t.get("draft_n", 0)):
                    raise ValueError(f"unexpected completion for {row['id']}")
                # Keep only the final answer. An unfinished reasoning block earns no credit.
                finished = not enabled or close in generated
                if enabled:
                    generated = generated[generated.index(close) + 1:] if finished else []
                answer = post("/detokenize", tokens=generated)["content"] if generated else ""
                item = dict(id=row["id"], task=row["task"], thinking=enabled, finished=finished,
                            correct=server.correct(row, answer), valid=valid_choice(row, answer),
                            tokens=t["predicted_n"], limit_hit=t["predicted_n"] >= limit,
                            model_ms=t["prompt_ms"] + t["predicted_ms"], choice=server.choice_letter(answer))
                print(json.dumps(item), file=log, flush=True)
                records.append(item)
            print(f"{i+1}/{len(rows)}", row["task"], item["tokens"], item["finished"], flush=True)
    scores = {}
    for enabled in (False, True):
        group = [s for s in records if s["thinking"] == enabled]
        scores["on" if enabled else "off"] = dict(
            count=len(group), correct=sum(s["correct"] for s in group), valid=sum(s["valid"] for s in group),
            limit_hit=sum(s["limit_hit"] for s in group), median_tokens=np.median([s["tokens"] for s in group]),
            median_model_ms=np.median([s["model_ms"] for s in group]))
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="completed local qbench output")
    p.add_argument("--kld", type=Path, help="BF16 logits for this reference, required for quality")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prism-bin", type=Path, help="compare packages on PrismML build 12368")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--quality-only", action="store_true", help="only score the WikiText tokens")
    mode.add_argument("--speed-only", action="store_true", help="only rerun the fixed-length requests")
    mode.add_argument("--thinking-pairs", action="store_true", help="run 32 paired prompts, 3072 tokens per answer")
    args = p.parse_args()
    quality_run = not (args.speed_only or args.thinking_pairs)
    if quality_run and not args.kld:
        p.error("quality evaluation needs --kld")
    ref = args.reference
    manifest = json.loads((ref / "manifest.json").read_text())
    cfg = argparse.Namespace(**manifest["config"])
    bins = args.prism_bin or Path(cfg.bin)
    revision = manifest["revision"]
    if args.prism_bin:
        revision = "cefef7c9d1415814ef2d00ca721ee1b8a6984d55"
        for exe in ("llama-server", "llama-perplexity"):
            version = subprocess.check_output([bins / exe, "--version"], text=True, stderr=subprocess.STDOUT)
            if f"build 12368, commit {revision[:9]}" not in version:
                raise ValueError(f"unexpected PrismML build of {exe}")
    elif (bins / "llama-revision").read_text().strip() != revision:
        raise ValueError("llama.cpp revision changed")
    prompt = json.loads((ref / "prompt.json").read_text())
    if len(prompt) != cfg.prompt:
        raise ValueError("invalid prompt length")
    tasks, frozen = [], {}
    if quality_run:
        vocab = json.loads((ref / "R0/gguf.json").read_text())["vocab"]
        ids = metrics.read_ids(args.kld, cfg.ctx, cfg.chunks, vocab)
        if prompt != ids[:cfg.prompt].tolist():
            raise ValueError("prompt mismatch")
    if not (args.speed_only or args.quality_only):
        tasks = load_tasks(Path(cfg.tasks))
        frozen = json.loads((ref / "task-token-ids.json").read_text())
        if weights.digest(Path(cfg.tasks)) != manifest["tasks_sha256"] or set(frozen) != {r["id"] for r in tasks}:
            raise ValueError("task set changed")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    common = ["-m", str(args.model), "-ngl", "999", "-t", str(cfg.threads), "-fa", "on",
              "-fit", "off", "-lv", "4", "-ctk", "f16", "-ctv", "f16"]
    commands = {}
    result = dict(file_bytes=args.model.stat().st_size, sha256=weights.digest(args.model), revision=revision)
    if quality_run:
        quality = [str(bins / "llama-perplexity"), *common, "-c", str(cfg.ctx), "-b", str(cfg.ctx),
                   "-ub", "512", "--kl-divergence-base", str(args.kld), "--kl-divergence"]
        commands["quality"] = quality
        write(out / "commands.json", commands)
        log = run_cmd(quality, out / "kl.log", gpu=True)
        kl = chunk_kl(log)
        if len(kl) != cfg.chunks:
            raise ValueError("incomplete KLD evaluation")
        result.update(quality=metrics.parse_kl(log), chunk_kl=kl.tolist())
        if result["quality"]["ppl_base_compressed"] != manifest["models"]["R0"]["quality"]["ppl_base_compressed"]:
            raise ValueError("reference PPL mismatch")
        write(out / "result.json", result)
        print(args.model, result["quality"], flush=True)
        if args.quality_only:
            return
    commands["server"] = [str(bins / "llama-server"), *common, "-c", str(cfg.server_ctx)]
    with server.server(commands["server"], out / "server.log") as port:
        write(out / "commands.json", commands)
        if args.thinking_pairs:
            result["thinking_pairs"] = thinking_pairs(port, tasks, frozen, out)
        else:
            result.update(server.evaluate(port, prompt, cfg, tasks, frozen, out))
    check_offload(out / "server.log")
    if args.thinking_pairs:
        write(out / "result.json", result)
        print(result["thinking_pairs"], flush=True)
        return
    if tasks:
        answers = list(map(json.loads, (out / "answers.jsonl").read_text().splitlines()))
        for task, scores in result["tasks"].items():
            scores["valid"] = sum(valid_choice(row, a["text"]) for row, a in zip(tasks, answers, strict=True)
                                  if row["task"] == task)
        base = list(map(json.loads, (ref / "R0/answers.jsonl").read_text().splitlines()))
        result["vs_bf16"] = metrics.task_deltas(base, answers)
    samples = list(map(json.loads, (out / "samples.jsonl").read_text().splitlines()))
    result["p99_content_gap_ms"] = np.quantile([t for s in samples for t in s["content_gaps_ms"]], .99)
    write(out / "result.json", result)
    print(result["speed"]["decode_tps"], result["tasks"], flush=True)


if __name__ == "__main__":
    main()
