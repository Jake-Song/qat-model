"""Integration assertions against real llama.cpp output."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
run = json.loads((root / "manifest.json").read_text())
assert run["status"] == "smoke_complete"
assert run["scored_tokens"] == 126
ref = run["models"]["R0"]
local = run["models"]["R2"]
assert local["weights"]["q8"]["mse"] > 0
assert local["quality"]["mean_kld"] > ref["quality"]["mean_kld"]
for name, model in run["models"].items():
    assert model["tasks"]["fixture"]["count"] == 3
    assert len((root / name / "samples.jsonl").read_text().splitlines()) == 3
    assert model["speed"]["decode_tps"]["mean"] > 0
if sys.argv[2] == "moe":
    control = run["models"]["C"]
    assert control["vs_R2"]["code_match"] == control["vs_R2"]["scale_match"] == 1
    assert len(local["layers"]) == 2
    assert all(layer["router_overlap"] == 1 for layer in ref["layers"])
    assert all(0 <= layer["router_overlap"] <= 1 for layer in local["layers"])
    assert local["layers"] == control["layers"]
    assert local["quality"] == control["quality"]
else:
    assert len(local["layers"]) == 6
print("Smoke checks passed")
