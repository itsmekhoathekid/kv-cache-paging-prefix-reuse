"""Recalculate latency percentiles from individual requests in a complete run."""
import csv
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from workload import fingerprint, MODEL, REV, OUTPUT


def verify(folder):
    meta = json.loads((folder / "config.json").read_text())
    if (meta['fixture'], meta['model'], meta['revision']) != (fingerprint(), MODEL, REV):
        raise ValueError("Expected the pinned fixture and model revision")
    args = meta['config']
    fields = ["rep", "apc", "concurrency", "workload", "phase"]

    def key(row):
        return tuple(str(row[k]) for k in fields)

    expected = {tuple(map(str, t)) for t in product(
        range(args["repeats"]), [0, 1], [1, 4], ["shared", "control"], ["first", "repeat"])}
    rows = defaultdict(list)
    for line in (folder / "requests.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "error" in row or row["output"] != OUTPUT or not 0 < row["ttft_ms"] <= row["total_ms"]:
            raise ValueError(f"Invalid request in {key(row)}")
        rows[key(row)].append(row)
    if set(rows) != expected:
        raise ValueError("Missing or unexpected measurement groups")

    with (folder / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    if len(summary) != len(expected) or set(map(key, summary)) != expected:
        raise ValueError("Summary does not cover all groups exactly once")
    for s in summary:
        reqs = rows[key(s)]
        n = args["n"] if s["phase"] == "repeat" else 1
        if int(s["ok"]) != n or int(s["errors"]) or sorted(r["idx"] for r in reqs) != list(range(n)):
            raise ValueError(f"Request count or index mismatch in {key(s)}")
        for field, pct in [("ttft", 50), ("ttft", 95), ("tpot", 50)]:
            ordered = sorted(r[field + "_ms"] for r in reqs)
            value = ordered[math.ceil(n * pct / 100) - 1]
            if not math.isclose(value, float(s[f"{field}_p{pct}_ms"])):
                raise ValueError(f"{field} p{pct} mismatch in {key(s)}")
        if not math.isclose(n * OUTPUT / float(s['seconds']), float(s['output_tok_s'])):
            raise ValueError(f"Throughput mismatch in {key(s)}")
        if s['hit_rate'] and not math.isclose(float(s['hit_rate']), float(s['hits']) / float(s['queries'])):
            raise ValueError(f"Counter mismatch in {key(s)}")
    print(f"Verified {sum(map(len, rows.values()))} requests in {len(rows)} groups.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
