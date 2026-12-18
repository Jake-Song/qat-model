"""Compare this PyTorch model with llama.cpp layer outputs saved by qbench."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import model

path, run = map(Path, sys.argv[1:3])
device = sys.argv[3] if len(sys.argv) > 3 else "cuda"
w = model.Weights(path)
ids = torch.tensor(json.loads((run / "prompt.json").read_text())[:128])
x = w.load("token_embd.weight", "cpu")[ids][None].to(device)
worst = 0.
with torch.no_grad():
    for i in range(w.layers):
        x = model.block(w.block(i, device=device), x)
        ref = np.fromfile(run / f"R0/layers/l_out-{i}.bin", "<f4").reshape(128, 2560)
        ref = torch.from_numpy(ref).to(device)
        error = ((x[0] - ref).norm() / ref.norm()).item()
        worst = max(worst, error)
        print(f"layer {i:2d} full={w.full[i]} relative error {error:.2e} max |h| {x.abs().max():.0f}")
print("worst", worst)
if worst > .02:
    raise SystemExit("PyTorch model disagrees with llama.cpp")
