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
if run["config"].get("methods"):
    for method in run["config"]["methods"]:
        candidate = run["models"][method]
        assert candidate["weights"]["q8"]["mse"] <= local["weights"]["q8"]["mse"]
        assert candidate["tensor_bytes"] == local["tensor_bytes"]
        if method in ("reference", "fp16"):
            assert candidate["vs_R2"]["scale_match"] == 1
        if method == "reference":
            assert candidate["vs_R2"]["code_match"] == 1
            assert candidate["quality"] == local["quality"]
        else:
            assert run["conversions"][method]["improved_blocks"] > 0
low = run["models"]["Q4"]
assert low["mean_bits"] < local["mean_bits"] < ref["mean_bits"]
assert low["weights"]["aligned"]["mse"] > local["weights"]["aligned"]["mse"]
assert "vs_R2" not in low
for name, model in run["models"].items():
    assert model["tasks"]["fixture"]["count"] == 3
    assert len((root / name / "samples.jsonl").read_text().splitlines()) == run["config"]["repeats"]
    assert model["speed"]["decode_tps"]["mean"] > 0
if sys.argv[2] == "hybrid":
    control = run["models"]["C"]
    assert control["vs_R2"]["code_match"] == control["vs_R2"]["scale_match"] == 1
    assert len(local["layers"]) == 2
    assert all(layer["mse"] > 0 for layer in local["layers"])
    assert local["layers"] == control["layers"]
    assert local["quality"] == control["quality"]
else:
    assert len(local["layers"]) == 6
print("Smoke checks passed")
