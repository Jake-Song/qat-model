"""Edit only the FP16 scales of the tied </think> row in a Bonsai PTQ1_0 GGUF."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .bonsai import PrismHeader


def rescale(row, gain):
    """Apply a scalar or one multiplier per group, in the stored Hadamard basis."""
    blocks = np.frombuffer(row, dtype=np.uint8).reshape(-1, 28).copy()
    factors = np.asarray(gain, dtype=np.float64)
    if factors.shape not in ((), (len(blocks),)):
        raise ValueError(f"expected one scalar or {len(blocks)} gains")
    if not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError("gains must be finite and positive")
    # Each 128-weight group stores 26 code bytes followed by a little-endian half.
    scales = blocks[:, 26:].view("<f2")
    with np.errstate(over="ignore", invalid="ignore"):
        scales[:] = scales.astype(np.float64) * factors.reshape(-1, 1)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("invalid FP16 scales after edit")
    return blocks.tobytes()


def edit(source, output, gain):
    if output.exists():
        raise FileExistsError(output)
    reader = PrismHeader(source)
    (width, rows), kind, offset = reader.entries["token_embd.weight"]
    if (kind != 143 or width % 128 or not reader.get_field("prism.hadamard.tied_output").contents()
            or "output.weight" in reader.entries):
        raise ValueError("expected a tied PTQ1_0 head")
    tokens = reader.get_field("tokenizer.ggml.tokens").contents()
    if len(tokens) != rows or tokens.count("</think>") != 1:
        raise ValueError("ambiguous token mapping")
    token = tokens.index("</think>")
    size = width // 128 * 28
    start = offset + token * size
    before = reader.data[start:start + size].tobytes()
    if len(before) != size:
        raise ValueError("truncated embedding table")
    after = rescale(before, gain)
    if after == before:
        raise ValueError("gain has no effect at FP16 precision")

    # Publish only a complete file. A hard link also prevents a concurrent overwrite.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        part = Path(tmp) / "model.gguf"
        shutil.copyfile(source, part)
        with part.open("r+b") as f:
            f.seek(start)
            f.write(after)
        output.hardlink_to(part)
    return dict(source=str(source), output=str(output), token=token, start=start,
                groups=width // 128, gain=gain, changed_bytes=sum(a != b for a, b in zip(before, after)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gain", type=float, help="multiply all scales by this value")
    group.add_argument("--gains", type=float, nargs="+", help="multipliers in PTQ1_0 storage order")
    args = parser.parse_args()
    print(json.dumps(edit(args.source, args.output, args.gains if args.gains is not None else args.gain)))
