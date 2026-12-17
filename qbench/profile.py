"""Summarize CUDA kernel time per qat-profile Nsight range."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys


def summarize(directory):
    db = sqlite3.connect((directory / "r2.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    result = defaultdict(list)
    for phase, start, end in db.execute("SELECT text,start,end FROM NVTX_EVENTS ORDER BY start"):
        if not phase or not re.fullmatch(r"decode_\d+|mixed_40_2008|prefill_2048", phase):
            continue
        kernels = db.execute("""
            SELECT s.value,k.end-k.start,k.graphId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE k.start>=? AND k.end<=?""", (start, end))
        elapsed, calls = Counter(), Counter()
        graph_nodes = 0
        for name, ns, graph in kernels:
            calls[name] += 1
            elapsed[name] += ns
            graph_nodes += bool(graph)
        if not elapsed:
            raise ValueError(f"No kernels in {phase}")
        result[phase].append(dict(graph_nodes=graph_nodes, calls=calls, kernel_ns=elapsed,
                                  range_ns=end-start))
    db.close()
    if len(result) != 13 or any(len(samples) != 3 for samples in result.values()):
        raise ValueError("Incomplete trace")
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
