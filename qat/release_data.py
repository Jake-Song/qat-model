"""Build the 512 calibration and QAT sequences used for the public L4 checkpoint."""
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .data import SEQ, chat, web


def main(raw, llama, tokenizer, out):
    tok = Tokenizer.from_file(str(tokenizer))
    patterns = ("src/*.cpp", "common/*.cpp", "ggml/src/*.c", "gguf-py/gguf/*.py")
    code = sorted(path for pattern in patterns for path in llama.glob(pattern))
    math = pq.read_table(raw / "gsm8k.parquet").to_pylist()
    rng = np.random.default_rng(0)
    sequences = []
    for name, docs, count in (
        ("en", web(raw / "c4-en.json.gz"), 192),
        ("ko", web(raw / "c4-ko.json.gz"), 192),
        ("code", [path.read_text(errors="ignore") for path in code], 96),
        ("math", [chat(row["question"], row["answer"]) for row in math], 32),
    ):
        ids = []
        for i in rng.permutation(len(docs)):
            ids.extend(tok.encode(docs[i][:12000] + "\n\n", add_special_tokens=False).ids)
            if len(ids) >= count * SEQ:
                break
        if len(ids) < count * SEQ:
            raise ValueError(f"insufficient tokens from {name}")
        sequences.append(np.array(ids[:count * SEQ], dtype=np.int32).reshape(count, SEQ))
    data = np.concatenate(sequences)
    np.save(out, data[rng.permutation(len(data))])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
