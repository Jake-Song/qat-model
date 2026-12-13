"""Isolate the official GGUF's unquantized SSM A values in a new R2 copy."""
import json
from pathlib import Path
import shutil
import sys

import gguf
import numpy as np

from . import metrics, server, weights
from .__main__ import check_offload, load_tasks, run_cmd, write


def patch(original, donor, dest):
    def ssm(path):
        return {t.name: t for t in gguf.GGUFReader(path).tensors if t.name.endswith(".ssm_a")}

    src = ssm(original)
    ref = ssm(donor)
    if not src or src.keys() != ref.keys():
        raise ValueError("SSM inventory mismatch")
    changes = {}
    with original.open("rb") as f, dest.open("xb") as out:
        shutil.copyfileobj(f, out, length=8 << 20)
        for name, a in src.items():
            b = ref[name]
            if (a.tensor_type != gguf.GGMLQuantizationType.F32 or a.tensor_type != b.tensor_type
                    or a.data.shape != b.data.shape or not np.isfinite(b.data).all()):
                raise ValueError(name)
            diff = np.abs(a.data - b.data)
            if diff.any():
                changes[name] = dict(changed=int(np.count_nonzero(diff)), max_abs=float(diff.max()))
                out.seek(a.data_offset)
                out.write(b.data.tobytes())
    if dest.stat().st_size != original.stat().st_size:
        raise ValueError("Unexpected control size")
    return changes


def measure(run, dest):
    model = dest / "control.gguf"
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "baseline_measured":
        raise ValueError("Run the primary benchmark first")
    config = manifest["config"]
    if weights.digest(Path(config["tasks"])) != manifest["tasks_sha256"]:
        raise ValueError("Task set changed")
    commands = json.loads((run / "R2/commands.json").read_text())
    for name in ("quality", "server"):
        cmd = commands[name]
        cmd[cmd.index("-m") + 1] = str(model)
    cmd = commands["server"]
    del cmd[cmd.index("--host"):]
    write(dest / "quality-command.json", commands["quality"])
    stats = dict(quality=metrics.parse_kl(run_cmd(commands["quality"], dest / "kl.log", True)))
    ids = json.loads((run / "task-token-ids.json").read_text())
    log = dest / "server.log"
    with server.server(cmd, log) as port, (dest / "answers.jsonl").open("w") as out:
        write(dest / "server-command.json", cmd)
        for row in load_tasks(Path(config["tasks"])):
            result = server.generate(port, ids[row["id"]], row["max_tokens"], False)
            print(json.dumps(dict(id=row["id"], task=row["task"], text=result["text"],
                                  correct=server.correct(row, result["text"]))), file=out)
    check_offload(log)

    def read(directory):
        return [json.loads(s) for s in (directory / "answers.jsonl").read_text().splitlines()]

    actual = read(dest)
    for label in ("R1", "R2"):
        baseline = read(run / label)
        stats[label] = dict(same_quality=stats["quality"] == manifest["models"][label]["quality"],
                            identical_answers=sum(a["text"] == b["text"] for a, b in zip(actual, baseline)),
                            paired=metrics.task_deltas(baseline, actual))
    write(dest / "control.json", stats)


if __name__ == "__main__":
    if sys.argv[1] == "patch":
        source, donor, out = map(Path, sys.argv[2:])
        out.mkdir()
        write(out / "changes.json", patch(source, donor, out / "control.gguf"))
    elif sys.argv[1] == "measure":
        measure(*map(Path, sys.argv[2:]))
    else:
        raise SystemExit("patch R2 R1 OUT or measure RUN OUT")
