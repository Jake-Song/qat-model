"""Single-sequence, local llama-server. Requests use frozen token IDs."""
from contextlib import contextmanager
import http.client
import json
import re
import socket
import subprocess
import time

from .metrics import summarize


@contextmanager
def server(cmd, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd.extend(["--host", "127.0.0.1", "--port", str(port), "-np", "1", "--no-ui",
                "--cache-ram", "0", "--no-cache-prompt", "--no-context-shift"])
    with log.open("wb") as f, subprocess.Popen(cmd, stdout=f, stderr=f) as proc:
        try:
            deadline = time.monotonic() + 600
            while proc.poll() is None and time.monotonic() < deadline:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                time.sleep(.2)
            else:
                raise RuntimeError(f"Server not ready, see {log}")
            yield port
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


@contextmanager
def post(port, endpoint, params):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", endpoint, json.dumps(params), {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"{endpoint}: HTTP {res.status} {res.read(1000)!r}")
        yield res
    finally:
        conn.close()


def generate(port, ids, length, fixed):
    params = dict(prompt=ids, n_predict=length, temperature=0, seed=42, stream=True,
                  cache_prompt=False, ignore_eos=fixed)
    start = time.perf_counter()
    stamps = []
    parts = []
    final = None
    with post(port, "/completion", params) as response:
        for raw in response:
            if not raw.startswith(b"data:") or raw[5:].strip() == b"[DONE]":
                continue
            event = json.loads(raw[5:])
            if event.get("content"):
                stamps.append((time.perf_counter() - start) * 1000)
                parts.append(event["content"])
            if event.get("stop"):
                final = event
                break
    elapsed = time.perf_counter() - start
    if not final or final.get("truncated"):
        raise RuntimeError("Missing final SSE event or prompt truncated")
    t = final["timings"]
    if t["cache_n"] or t["prompt_n"] != len(ids) or t.get("draft_n", 0):
        raise ValueError(f"Prompt tokens, cache or speculation mismatch: {t}")
    if fixed and (t["predicted_n"] != length or not stamps):
        raise ValueError(f"Unexpected generation length or empty response: {t}")
    return dict(text="".join(parts), timings=t, e2e_ms=1000 * elapsed,
                first_content_ms=stamps[0] if stamps else None,
                content_gaps_ms=[b - a for a, b in zip(stamps, stamps[1:])],
                e2e_output_tps=t["predicted_n"] / elapsed,
                prefill_tps=t["prompt_per_second"], decode_tps=t["predicted_per_second"])


def choice_letter(text):
    match = re.match(r"^\(?([A-Z])(?:\b|\))", text.strip())
    return match[1] if match else None


def correct(row, text):
    expected = row["answer"].strip()
    text = text.strip()
    if row["mode"] == "choice":
        return choice_letter(text) == expected
    if row["mode"] == "number":
        matches = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
        return bool(matches and matches[-1] == expected)
    if row["mode"] == "exact":
        return text == expected
    raise ValueError(f"Unknown task mode {row['mode']}")


def evaluate(port, prompt, args, tasks, reference_ids, directory):
    for _ in range(args.warmups):
        generate(port, prompt, args.generate, True)
    with (directory / "samples.jsonl").open("w") as f:
        samples = []
        for _ in range(args.repeats):
            sample = generate(port, prompt, args.generate, True)
            samples.append(sample)
            print(json.dumps(sample, allow_nan=False), file=f, flush=True)
    scores = {}
    with (directory / "answers.jsonl").open("w") as f:
        for row in tasks:
            with post(port, "/tokenize", dict(content=row["prompt"], add_special=True,
                                              parse_special=True)) as response:
                ids = json.load(response)["tokens"]
            if ids != reference_ids.setdefault(row["id"], ids):
                raise ValueError("Tokenizer mismatch for task " + str(row["id"]))
            result = generate(port, ids, row["max_tokens"], False)
            ok = correct(row, result["text"])
            scores.setdefault(row["task"], []).append(ok)
            print(json.dumps(dict(id=row["id"], task=row["task"], correct=ok, **result),
                             ensure_ascii=False, allow_nan=False), file=f, flush=True)
    return dict(speed=summarize(samples),
                tasks={k: dict(correct=sum(v), count=len(v), accuracy=sum(v)/len(v))
                       for k, v in scores.items()})
