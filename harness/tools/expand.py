"""Choose first-exposure sources across ranked manifests, then use the normal frozen runner."""

import os
import json
import fcntl
import argparse
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dojo_batch import HERE, ROOT, read, require, sha, ordering, selection, submit

MANIFESTS = {
    "simple:approach": "simple_approach_ranked",
    "simple:balanced": "simple_center_ranked",
    "O03": "dojo106",
    "H01": "dojo106",
    "I04": "dojo106",
    "R02": "retail_ranked",
    "grail:bottle": "grail_ranked",
    "simple:faucet": "simple_faucet_ranked",
}
KEY = "FLYWHEEL_FIRST_EXPOSURE"


def manifest(code):
    return HERE / "manifests" / (MANIFESTS[code] + ".json")


def history(workspace, candidates, ignore=None):
    """Unaudited contracts reserve their raw inputs without credit for completed trials."""
    past = defaultdict(list)
    for path in sorted(
        (workspace / "experiments").glob("????-??/??/*_humano_replay*/experiment.json")
    ):
        root = path.parent
        if root == ignore:
            continue
        cases = [r for r in read(path)["cases"] if r["raw_sha"] in candidates]
        if not cases:
            continue
        contract = root / "contract.sha256"
        if contract.exists():
            check = read(contract)
            require(
                check.get("experiment.json") == sha(path)
                and all(sha(root / k) == v for k, v in check.items()),
                "prior contract drift " + str(root),
            )
        audit = root / "execution_audit.json"
        evidence = read(audit) if audit.exists() and contract.exists() else {}
        for row in cases:
            label = "unverified"
            if evidence.get("passed"):
                name = row["name"]
                done = read(root / "cases" / name / "done.json")
                require(
                    evidence["cases"][name] == done and done["attempts"] > 0,
                    "prior case drift " + name,
                )
                label = "audited"
            past[row["raw_sha"]].append([root.name, row["name"], label])
    return past


def catalogue(codes):
    entries = {}
    for code in codes:
        p = manifest(code)
        source = read(p)["cohorts"][code]
        n = len(ordering(source))
        entries[code] = selection(p, code, 1, n) if n else []
    return entries


def ready(row):
    from simple_inputs import check, resolve
    from tools.faucet_center import window_fits

    ep = row["episode"]
    require(resolve(ep)[3] == row["raw_sha"], "ranking source mismatch")
    return window_fits(row["cue"], check(ep)["length"] + 101)


def plan(entries, past, limit):
    require(limit > 0, "positive count per cohort")
    owners = {}
    result = {}
    for code, rows in entries.items():
        reasons = Counter()
        chosen = []
        screened = []
        for rank, row in enumerate(rows, 1):
            key = row["raw_sha"]
            if key in past:
                status = "audited" if any(x[-1] == "audited" for x in past[key]) else "unverified"
            elif key in owners:
                status = "other_selection"
            elif code == "simple:balanced" and not ready(row):
                status = "centering_window"
                screened.append(
                    dict(
                        rank=rank,
                        selector=row["selector"],
                        raw_sha=key,
                        closure=row["cue"],
                        reason=status,
                    )
                )
            elif len(chosen) == limit:
                status = "pending"
            else:
                owners[key] = code
                status = "selected"
                chosen.append(dict(rank=rank, selector=row["selector"], raw_sha=key))
            reasons[status] += 1
        result[code] = dict(
            eligible=len(rows), counts=dict(reasons), selected=chosen, screened=screened
        )
    return result


def spans(selected):
    batch = []
    for row in selected:
        if batch and row["rank"] != batch[-1]["rank"] + 1:
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def bind(folder, record, files):
    """Recheck the absence of other contracts just before the simulation freezes."""
    if KEY not in os.environ:
        return
    spec = record["source_selection"]
    scope = json.loads(os.environ[KEY])
    actual = [
        dict(rank=i, selector=r["name"].replace("_", ":", 1), raw_sha=r["raw_sha"])
        for i, r in enumerate(record["cases"], spec["first"])
    ]
    keys = {x["raw_sha"] for x in actual}
    require(
        scope["code"] == spec["code"]
        and scope["sha256"] == spec["sha256"]
        and scope["selected"] == actual
        and len(keys) == len(actual),
        "first-exposure selection drift",
    )
    require(not history(ROOT, keys, ignore=folder), "new matching replay contract")
    tool = Path(__file__).resolve()
    require(scope["implementation"] == sha(tool), "first-exposure implementation drift")
    files.append(tool)
    record["first_exposure"] = scope
    record["purpose"]["known_confounders"].append(
        "First exposure within local harness experiment contracts by exact raw file SHA-256. No cross-encoding identity claim."
    )


def expand(codes, limit, execute):
    require(
        len(codes) == len(set(codes)) and KEY not in os.environ, "duplicate or nested scheduling"
    )
    with (HERE / "dojo_batch.py").open() as lock:
        if execute:
            fcntl.flock(lock, fcntl.LOCK_EX)
        hashes = {code: sha(manifest(code)) for code in codes}
        entries = catalogue(codes)
        keys = {v["raw_sha"] for rows in entries.values() for v in rows}
        batches = plan(entries, history(ROOT, keys), limit)
        print(json.dumps(batches, indent=1), flush=True)
        if execute:
            for code, batch in batches.items():
                for chunk in spans(batch["selected"]):
                    scope = dict(
                        implementation=sha(Path(__file__)),
                        code=code,
                        sha256=hashes[code],
                        selected=chunk,
                        screened=batch["screened"],
                    )
                    os.environ[KEY] = json.dumps(scope)
                    try:
                        submit(manifest(code), code, chunk[0]["rank"], len(chunk))
                    finally:
                        del os.environ[KEY]
    return batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs="+", choices=MANIFESTS)
    parser.add_argument("--count", type=int, required=True, help="maximum per cohort")
    parser.add_argument("--run", action="store_true", help="launch physics and verify exports")
    args = parser.parse_args()
    expand(args.codes, args.count, args.run)
