"""Build training tokens and a disjoint held-out text. No Wikipedia, MMLU or KMMLU."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq

SEQ = 512
# Share of training sequences per source.
MIX = dict(en=.28, ko=.28, code=.18, chat_en=.10, chat_ko=.10, math=.06)


def chat(user, reply):
    return (f"<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            f"{reply.strip()}<|im_end|>\n")


def web(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line)["text"].strip() for line in f]


def sources(raw, llama):
    rows = lambda name: pq.read_table(raw / name).to_pylist()
    files = subprocess.check_output(["git", "-C", llama, "ls-files", "*.py", "src/*.cpp", "common/*.cpp",
                                     "tools/*.cpp", "ggml/src/*.c"], text=True).split()
    return dict(
        en=web(raw / "c4-en.json.gz"), ko=web(raw / "c4-ko.json.gz"),
        code=[(llama / f).read_text(errors="ignore") for f in files],
        chat_en=[chat(r["instruction"] + ("\n" + r["input"] if r["input"] else ""), r["output"])
                 for r in rows("alpaca.parquet")],
        chat_ko=[chat(r["instruction"], r["output"]) for r in rows("koalpaca.parquet")],
        math=[chat(r["question"], r["answer"]) for r in rows("gsm8k.parquet")])


def tokenize(binary, model, text, path):
    path.write_text(text)
    out = subprocess.check_output([binary, "-m", model, "-f", path, "--ids", "--log-disable"], text=True)
    return np.array(json.loads(out[out.index("["):]), dtype=np.int32)



def main(raw, llama, binary, model, dest, sequences):
    rng = np.random.default_rng(0)
    dest.mkdir(parents=True, exist_ok=True)
    train, held = [], []
    for name, docs in sources(raw, llama).items():
        order = rng.permutation(len(docs))
        cut = max(8, len(docs) // 20)  # held-out documents never enter training
        need = int(np.ceil(sequences * MIX[name]))
        for ids, count, out in ((order[:cut], 24, held), (order[cut:], need, train)):
            text, size = [], 0
            for i in ids:
                doc = docs[i][:12000]
                text.append(doc)
                size += len(doc.encode())
                if size > count * SEQ * 7:
                    break
            tokens = tokenize(binary, model, "\n\n".join(text), dest / "tmp.txt")
            n = len(tokens) // SEQ
            print(name, "docs", len(text), "sequences", n, "wanted", count, flush=True)
            chunk = tokens[:n * SEQ].reshape(n, SEQ)
            if out is train:
                out.append(chunk[rng.permutation(n)[:count]])
            else:
                out.append("\n\n".join(text)[:count * SEQ * 2])
    (dest / "tmp.txt").unlink()
    train = np.concatenate(train)
    np.save(dest / "train.npy", train[rng.permutation(len(train))])
    (dest / "heldout.txt").write_text("\n\n".join(held))
    print("train", train.shape, "heldout bytes", (dest / "heldout.txt").stat().st_size)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]), int(sys.argv[6]))
