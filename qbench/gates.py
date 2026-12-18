"""Exploratory comparison against R2. No final grade from a development run."""
import json
from pathlib import Path
import sys

import numpy as np


def task_interval(pair, rng):
    """Resample paired outcomes (-1, 0, +1), never the two accuracies separately."""
    n = pair["n"]
    lost, gained = pair["lost"], pair["gained"]
    if not lost + gained:
        return None  # Resampling all ties would give a misleading zero-width CI.
    outcomes = rng.multinomial(n, [lost/n, gained/n, (n-lost-gained)/n], size=10000)
    delta = (outcomes[:, 1] - outcomes[:, 0]) * (100 / n)
    return np.quantile(delta, [.025, .975]).tolist()


def evaluate(run):
    models = run["models"]
    base = models["R2"]
    rng = np.random.default_rng(42)
    result = {}
    for key, model in models.items():
        if key in ("R0", "R2") or key in run["config"].get("extra", {}):
            continue
        changes = {}
        for metric in ("mean_kld", "p999_kld", "ppl"):
            changes[metric] = 100 * (model["quality"][metric] / base["quality"][metric] - 1)
        changes["weight_mse"] = 100 * (model["weights"]["q8"]["mse"] / base["weights"]["q8"]["mse"] - 1)
        for name in ("prefill_tps", "decode_tps", "e2e_output_tps"):
            changes[name] = 100 * (model["speed"][name]["mean"] / base["speed"][name]["mean"] - 1)
        screen = {
            "mse_down": changes["weight_mse"] < 0,
            "mean_kl": changes["mean_kld"] <= 2,
            "ppl": changes["ppl"] <= .2,
            "throughput": all(changes[k] >= -3 for k in changes if k.endswith("_tps")),
        }
        repeat = base["speed"]["repeat_recommended"] or model["speed"]["repeat_recommended"]
        pairs = {name: dict(**pair, bootstrap95_pp=task_interval(pair, rng))
                 for name, pair in model["paired_tasks"]["R2"].items()}
        result[key] = dict(change_pct_vs_R2=changes, paired_vs_R2=pairs, repeat_speed=repeat)
        if key in run["config"]["methods"]:
            result[key]["screen"] = screen
            result[key]["screen_status"] = (
                "reject" if not all(v for k, v in screen.items() if k != "throughput")
                else "repeat_speed" if repeat else "retain" if screen["throughput"] else "reject")
    return result


if __name__ == "__main__":
    run = json.loads(Path(sys.argv[1]).read_text())
    if run["status"] not in ("baseline_measured", "local_measured"):
        raise ValueError("Expected a complete baseline run")
    print(json.dumps(evaluate(run), indent=2, allow_nan=False))
