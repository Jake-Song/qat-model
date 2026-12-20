"""Local GPU regression. Run with PRISM_SM75_TEST=1 after scripts/build-prism-sm75.sh."""
import filecmp
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qbench import metrics, server
from qbench.__main__ import check_offload, load_tasks, run_cmd


STOCK = Path("build/llama-prism-b12368-cefef7c")
TUNED = Path("build/prism-sm75-opt")
DATA = Path("runs/check-dev-data")
MODEL = "runs/bonsai-001/Ternary-Bonsai-2-4B-PTQ1_0.gguf"
ARGS = ["-m", MODEL, "-ngl", "999", "-t", "8", "-fa", "on", "-fit", "off", "-lv", "4",
        "-ctk", "f16", "-ctv", "f16"]


def complete(port, ids, length, fixed):
    params = dict(prompt=ids, n_predict=length, temperature=0, seed=42, return_tokens=True,
                  ignore_eos=fixed, stream=False, cache_prompt=False)
    with server.post(port, "/completion", params) as res:
        reply = json.load(res)
    t = reply["timings"]
    if (reply.get("truncated") or t["prompt_n"] != len(ids) or t["cache_n"] or t.get("draft_n", 0)
            or not reply["tokens"] or (fixed and len(reply["tokens"]) != length)):
        raise ValueError(f"Unexpected completion for {len(ids)} input tokens, {t}")
    return reply["tokens"]


@unittest.skipUnless(os.getenv("PRISM_SM75_TEST") == "1", "requires local SM75 GPU and Bonsai files")
class PrismSm75Test(unittest.TestCase):
    def test_same_runner_logits_and_tokens(self):
        for exe in ("llama-perplexity", "llama-server"):
            self.assertTrue(filecmp.cmp(STOCK / exe, TUNED / exe, shallow=False))
        self.assertFalse(filecmp.cmp(STOCK / "libggml-cuda.so", TUNED / "libggml-cuda.so", shallow=False))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ub in (1, 512):
                # Compare the full compressed distribution at every scored position.
                paths = []
                for folder in (STOCK, TUNED):
                    path = root / f"{folder.name}-{ub}.kld"
                    paths.append(path)
                    cmd = [str(folder / "llama-perplexity"), *ARGS, "-c", "512", "-b", "512",
                           "-ub", str(ub), "--chunks", "4", "-f", str(DATA / "dev.txt"),
                           "--kl-divergence-base", str(path)]
                    run_cmd(cmd, path.with_suffix(".log"), gpu=True)
                    prompt = metrics.read_ids(path, 512, 4, 248320).tolist()
                self.assertTrue(filecmp.cmp(*paths, shallow=False), f"ub={ub}")
                for path in paths:
                    path.unlink()
            tasks = load_tasks(DATA / "dev.jsonl")
            # Include both sides of the tile, dispatch and microbatch boundaries.
            lengths = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 79, 80, 81,
                       95, 96, 97, 111, 112, 113, 127, 128, 129, 160, 192, 224, 255, 256, 257, 384, 511,
                       512, 513, 768, 1024, 2048)
            cases = {n: (prompt[:n], 256 if n == 2048 else 16, True)
                     for n in lengths}
            reference = {}
            for folder in (STOCK, TUNED):
                log = root / (folder.name + ".log")
                with server.server([str(folder / "llama-server"), *ARGS, "-c", "4096"], log) as port:
                    check_offload(log)
                    if folder == STOCK:
                        for row in tasks:
                            params = dict(content=row["prompt"], add_special=True, parse_special=True)
                            with server.post(port, "/tokenize", params) as res:
                                cases[row["id"]] = json.load(res)["tokens"], row["max_tokens"], False
                    for key, args in cases.items():
                        with self.subTest(prompt=key):
                            tokens = complete(port, *args)
                            if folder == STOCK:
                                reference[key] = tokens
                            else:
                                self.assertEqual(tokens, reference[key])
