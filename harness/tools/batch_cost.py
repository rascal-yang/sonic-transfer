"""Attribute recorded wall intervals and aggregate worker time separately."""

import json
import sys
from datetime import datetime
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def clock(value):
    t = datetime.fromisoformat(value)
    if t.utcoffset() is None:
        raise ValueError("missing UTC offset")
    return t.timestamp()


def union(intervals):
    total = end = 0.0
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("negative interval")
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total


def report(paths, strict):
    records = []
    tasks = {}
    windows = []
    spans = []
    workers = []
    seen = set()
    for root in paths:
        if root in seen:
            raise ValueError("duplicate experiment")
        seen.add(root)
        t = read(root / "timing.json")
        windows.append((clock(t["start"]), clock(t["end"])))
        records.append(dict(experiment=root.name, timing=t))
        if "_humano_replay" not in root.name:
            continue
        audit = read(root / "execution_audit.json")
        if not audit["passed"]:
            raise ValueError(root)
        for row in read(root / "experiment.json")["cases"]:
            c = root / "cases" / row["name"]
            trials = sorted(c.glob("try*/result.json"))
            done = read(c / "done.json")
            if done != audit["cases"][row["name"]] or len(trials) != done["attempts"]:
                raise ValueError(c)
            a = tasks.setdefault(
                row["task"], dict(sources=set(), attempts=0, physical=0, worker_s=0, steps=0)
            )
            a["sources"].add(row["raw_sha"])
            for f in trials:
                v = read(f)
                left, right = clock(v["started_at"]), clock(v["ended_at"])
                if (
                    v["status"] != "complete"
                    or not windows[-1][0] <= left <= right <= windows[-1][1]
                ):
                    raise ValueError(f)
                spans.append((left, right))
                workers.append(v["simulation_wall_s"])
                a["attempts"] += 1
                a["physical"] += int(v["physical"])
                a["worker_s"] += v["simulation_wall_s"]
                a["steps"] += v["steps"]
    elapsed = max(b for a, b in windows) - min(a for a, b in windows)
    for a in tasks.values():
        a["sources"] = len(a["sources"])
    ids = {p.name for p in paths}
    return dict(
        records=records,
        elapsed_s=elapsed,
        recorded_batch_union_s=union(windows),
        between_recorded_batches_s=elapsed - union(windows),
        trial_union_s=union(spans),
        trial_worker_s=sum(workers),
        tasks=tasks,
        current_strict_from_batches=[
            v["source_id"] for v in read(strict)["train"] if v["experiment_id"] in ids
        ],
    )


if __name__ == "__main__":
    roots = [Path(v).resolve() for v in sys.argv[1:]]
    if not roots:
        raise SystemExit("provide completed batch directories")
    print(json.dumps(report(roots, Path(__file__).resolve().parents[1] / "strict.json"), indent=1))
