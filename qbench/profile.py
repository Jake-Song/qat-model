"""Summarize qat-profile Nsight ranges and a separate MoE route replay."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys


def read_routes(path):
    routes = defaultdict(list)
    with path.open() as f:
        for phase, step, layer, n, *values in csv.reader(f):
            counts = list(map(int, values))
            if len(counts) != 256 or sum(counts) != 8 * int(n) or min(counts) < 0:
                raise ValueError("Bad router row")
            routes[phase, int(step)].append((layer, int(n), counts))
    return routes


def summarize(directory):
    routes = read_routes(directory / "routes.csv")
    db = sqlite3.connect((directory / "r2.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    result = defaultdict(list)
    for phase, start, end in db.execute("SELECT text,start,end FROM NVTX_EVENTS ORDER BY start"):
        if not phase or not re.fullmatch(r"decode_\d+|mixed_40_2008|prefill_2048", phase):
            continue
        kernels = db.execute("""
            SELECT s.value,d.value,k.end-k.start,k.graphId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName JOIN StringIds d ON d.id=k.demangledName
            WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (start, end))
        elapsed, calls = Counter(), Counter()
        graph_nodes = 0
        widths = []
        waiting = False
        for name, full, ns, graph in kernels:
            calls[name] += 1
            elapsed[name] += ns
            graph_nodes += bool(graph)
            if name == "mm_ids_helper":
                waiting = True
            elif waiting and name == "mul_mat_q":
                widths.append(int(re.search(r"mul_mat_q<[^,]+, \(int\)(\d+),", full)[1]))
                waiting = False
        # At the pinned revision MoE MMQ has two projections per layer,
        # fused gate/up and down. The last layer only sees requested outputs.
        rows = routes.pop((phase, len(result[phase])))
        if not elapsed or len(rows) != (80 if phase.startswith("mixed") else 40):
            raise ValueError(f"Unpaired trace {phase}")
        tiles = defaultdict(Counter)
        index = 0
        for i, (layer, n, counts) in enumerate(rows):
            if layer != f"ffn_moe_topk-{i % 40}":
                raise ValueError("Unexpected layer order")
            rec = tiles[n]
            rec["layers"] += 1
            rec["rows"] += sum(counts)
            rec["active_experts"] += sum(bool(x) for x in counts)
            if n > 8:
                j = widths[index]
                if widths[index+1] != j or rec.get("width", j) != j:
                    raise ValueError("Inconsistent expert tile widths")
                rec["width"] = j
                rec["unused_slots"] += sum(-x % j for x in counts)
                index += 2
        if waiting or index != calls["mm_ids_helper"] or index != len(widths):
            raise ValueError("Unmatched MoE MMQ projections")
        result[phase].append(dict(graph_nodes=graph_nodes, calls=calls, kernel_ns=elapsed,
                                  range_ns=end-start, route_groups=tiles))
    db.close()
    if routes or len(result) != 13 or any(len(samples) != 3 for samples in result.values()):
        raise ValueError("Incomplete trace")
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
