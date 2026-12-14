"""Publish a file-backed, deduplicated view of ContactFrames after export verification."""

import json, sys, tempfile, os
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.contact_quality import ContactFrames, HERE, read, sha, require

OUT = HERE / "strict.json"
OLD = "20261213_1702_humano_v22_roundtrip"


def proof(row):
    p = Path(row["verification"])
    contract = read(p / "contract.sha256")
    require(
        contract.get("experiment.json") == sha(p / "experiment.json")
        and all(sha(p / k) == v for k, v in contract.items()),
        "verification contract",
    )
    record = read(p / "execution_audit.json")
    if p.name == OLD:
        rows = [json.loads(line) for line in (p / "results.jsonl").read_text().splitlines()]
        require(record["all_match"] and len(rows) == record["episodes"], "historical replay")
    else:
        require(record["passed"] and record["published"] == row["root"], "verification publication")
        rows = record["results"]
    hits = [v for v in rows if v["integration"] == row["integration"]]
    require(len(hits) == 1, "ambiguous integration")
    x = hits[0]
    require(
        x["accepted"]
        and x["match"]
        and x["experiment"] == row["experiment_id"]
        and all(x[k] == row[k] for k in ("dataset", "episode", "frames"))
        and x["steps"] == 4 * x["frames"],
        "replay result mismatch",
    )
    return sha(p / "execution_audit.json")


def timing(r):
    if r["task"] != "faucet":
        return None
    f = r["faucet"]
    return dict(
        first_native_tick=f["first_native"],
        source_stop_exclusive=f["source_stop"],
        during_source=f["first_native"] < f["source_stop"],
        hold_ticks_to_target=max(0, f["first_native"] - f["source_stop"] + 1),
    )


def inputs():
    return {
        k: sha(HERE / k)
        for k in (
            "training.json",
            "motion_audit.json",
            "contact_quality.json",
            "tools/strict_index.py",
        )
    }


def assemble():
    h = inputs()
    reader = ContactFrames()
    base = read(HERE / "training.json")
    rows = [
        dict(r, verification_audit_sha256=proof(r), faucet_timing=timing(r)) for r in reader.rows
    ]
    require(h == inputs(), "index changed during verification")
    return dict(
        fps=50,
        frames=len(reader),
        episodes=len(rows),
        train=rows,
        checks=base["checks"],
        catalog_sha256=base["catalog_sha256"],
        signatures=h,
        by_source=dict(Counter(r["source"] for r in rows)),
        by_task=dict(Counter(r["task"] for r in rows)),
    )


def build():
    obj = assemble()
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        path = Path(temp) / OUT.name
        path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1) + "\n")
        require(read(path) == obj and obj["signatures"] == inputs(), "changed strict selection")
        os.replace(path, OUT)
    return obj


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        obj = assemble()
        require(read(OUT) == obj, "stale strict index")
    else:
        require(len(sys.argv) == 1, "use --check or no arguments")
        obj = build()
    print(OUT, obj["episodes"], obj["frames"], obj["by_source"])
