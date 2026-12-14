"""Promote an already verified variant only when the current source misses strict gates."""

import json
import os
from pathlib import Path
import sys
import tempfile
import fcntl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.training import here, read, sha, require, audit, legacy
from tools.dataset import validate, validate_reviewers
from tools.precision import assess
from tools.contact_quality import inspect, issues


def screen(row):
    motion = assess(row, False)
    contact = inspect(row)
    return motion["flags"] + issues(row["task"], contact)


def eligible(row, alt):
    if alt.get("reason") != "duplicate" or alt["flags"] or alt.get("proxy"):
        return False
    if any(row[k] != alt[k] for k in ("task", "source", "source_sha256")):
        return False
    if row["task"] == "faucet":
        a, b = row["faucet"], alt["faucet"]
        if a["first_native"] < a["source_stop"] and b["first_native"] >= b["source_stop"]:
            return False
    if row["task"] == "can" and row["can"]["reencoded"] and not alt["can"]["reencoded"]:
        return False
    return True


def choose(data, inspect_variant=screen):
    """Keep stable input order and quality exclusions. Only replace failures with full passes."""
    train = []
    excluded = list(data["excluded"])
    decisions = []
    integrations = {r["integration"] for r in data["train"]}
    start = 0
    for row in data["train"]:
        current = {k: v for k, v in row.items() if k not in ("start", "stop")}
        pool = [
            (i, a)
            for i, a in enumerate(excluded)
            if eligible(current, a) and a["integration"] not in integrations
        ]
        if pool:
            flags = inspect_variant(current)
            if flags:
                for i, alt in pool:
                    alt_flags = inspect_variant(alt)
                    decisions.append(
                        dict(
                            source_sha256=row["source_sha256"],
                            original=row["source_id"],
                            original_flags=flags,
                            alternative=alt["source_id"],
                            alternative_flags=alt_flags,
                            promote=not alt_flags,
                        )
                    )
                    if alt_flags:
                        continue
                    excluded[i] = dict(current, reason="duplicate")
                    current = {k: v for k, v in alt.items() if k != "reason"}
                    integrations.add(current["integration"])
                    break
        end = start + current["frames"]
        train.append(dict(current, start=start, stop=end))
        start = end
    return dict(data, train=train, excluded=excluded, frames=start), decisions


def main():
    path = here / "training.json"
    prev = sha(path)
    src = read(path)
    validate_reviewers(src)
    validate(src["train"], src["frames"])
    out, decisions = choose(src)
    validate(out["train"], out["frames"])
    if not any(r["promote"] for r in decisions):
        print("No strict substitutions required")
        return
    catalog = read(here / "catalog.json")
    raw = [*legacy(), *catalog["new"], *catalog["duplicates"]]
    for before, after in zip(src["train"], out["train"], strict=True):
        if before["integration"] == after["integration"]:
            continue
        (original,) = [
            r
            for r in raw
            if r["path"] == after["path"] and r["integration"] == after["integration"]
        ]
        require(
            audit(original) == {k: v for k, v in after.items() if k not in ("start", "stop")},
            "candidate review mismatch",
        )
    out["variant_selection"] = dict(
        implementation=sha(__file__),
        contact=sha(here / "tools/contact_quality.py"),
        decisions=decisions,
    )
    with tempfile.NamedTemporaryFile("w", dir=here, delete=False) as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    try:
        require(
            prev == sha(path) and sha(here / "catalog.json") == out["catalog_sha256"],
            "catalog changed",
        )
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)
    print("Promoted", [v["alternative"] for v in decisions if v["promote"]])


if __name__ == "__main__":
    # Invoked under flywheel's refresh lock. Direct execution uses the same lock.
    if sys.argv[1:] == ["--during-refresh"]:
        main()
    else:
        with (here / "flywheel").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            main()
