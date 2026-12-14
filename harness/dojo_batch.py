"""Bind a declared rank range to each normal flywheel experiment before stepping."""

import os, subprocess, sys, tempfile, json, fcntl
from pathlib import Path
from dojo_screen import START, WARE, HERE, recipe, screen, door
from sonic_transfer.common import ROOT, now, read, require, sha, digest

KEY = "DOJO_RANKS"
EXCLUSIONS = {
    "carton IK residual",
    "initial overlap",
    "hand order or lag mismatch",
    "missing handle grip",
    "ambiguous marker closure",
    "wrist range",
    "fingers did not turn inward",
}


def ordering(c):
    return sorted(
        (v for v in c["rows"] if v["status"] == "eligible"),
        key=lambda v: (v["distance"], v["episode"]),
    )


def prepare(path, data):
    for code, c in data.items():
        require(
            [r["episode"] for r in c["rows"]] == list(range(START[code], 50)), "missing episode"
        )
        for r in c["rows"]:
            if r.get("reason") in EXCLUSIONS and r["error"].rstrip().endswith(
                "ValueError: " + r["reason"]
            ):
                r["status"] = "excluded"
                del r["error"]
        print(code, len(ordering(c)), [v["episode"] for v in ordering(c)[:6]])
    require(set(data) == set(START), "missing task")
    ids = [r["raw_sha"] for c in data.values() for r in c["rows"]]
    require(len(ids) == len(set(ids)), "repeated source")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        json.dump(
            dict(finished=now(), screen_sha=sha(HERE / "dojo_screen.py"), cohorts=data),
            out,
            allow_nan=False,
            indent=1,
        )


def selection(path, code, start, count):
    data = read(path)
    if code == "R02":
        from retail_rank import validate

        c = validate(data)
    elif code == "grail:bottle":
        from grail_screen import validate_manifest

        c = validate_manifest(data)
    elif code == "simple:approach":
        from tools.faucet_transfer import validate

        c = validate(data)
    elif code == "simple:balanced":
        from tools.faucet_holdout import validate

        c = validate(data)
    elif code == "simple:faucet":
        from simple_batch import validate_manifest

        c = validate_manifest(data)
    else:
        require(data["screen_sha"] == sha(HERE / "dojo_screen.py"), "screen changed")
        c = data["cohorts"][code]
        require(
            c["seed"] == str(recipe(code)[1])
            and read(Path(c["seed"]) / "profile.json")["raw_sha"] == c["seed_sha"],
            "seed drift",
        )
    rows = ordering(c)
    require(start >= 1 and count >= 1 and start + count - 1 <= len(rows), "invalid rank range")
    return rows[start - 1 : start + count - 1]


def match_door(folder, record, files):
    from warehouse_reset import sites

    root = WARE.parents[1]
    for name, h in read(root / "contract.sha256").items():
        require(sha(root / name) == h, "door seed contract")
    hashes = read(root / "hashes.json")
    for p in [
        root / "physics.json",
        *[WARE / k for k in ("scene.xml", "profile.json", "input.npz", "reference.npz")],
    ]:
        require(sha(p) == hashes[str(p)], "door input drift")
        files.append(p)
    files.extend(
        root / k
        for k in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
    )
    files.extend(WARE / k for k in ("placement.json", "try05/plan.json", "try05/replay.json"))
    prior = read(WARE / "profile.json")
    old = read(root / "experiment.json")
    audit = read(root / "execution_audit.json")
    cert = read(WARE / "try05/replay.json")
    offsets = sites(0)
    require(
        audit["passed"]
        and audit["cases"][WARE.name]["selected"] == "try05"
        and cert["certified"]
        and all(cert["matched"].values())
        and offsets[4] == read(WARE / "try05/plan.json")["offset"],
        "door certificate",
    )
    with tempfile.TemporaryDirectory() as td:
        _, q, b, h = door(Path(td), 0)
        require(
            [digest(x) for x in (q, b, h)]
            == [prior[k + "_sha"] for k in ("initial", "body", "hand")],
            "door reconstruction",
        )
    require(
        old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["budget"] == record["budget"]
        and old["control"] == record["control"]
        and all(
            old["physics"][k] == record["physics"][k]
            for k in ("pd_parameters", "acceptance_thresholds", "factory")
        ),
        "door interface",
    )
    for row in record["cases"]:
        require(
            row["transfer_sites"] == offsets
            and row["raw_sha"] != prior["raw_sha"]
            and row["episode"] >= START["I04"]
            and all(
                row[k] == prior[k]
                for k in (
                    "source",
                    "task",
                    "instruction",
                    "code",
                    "target",
                    "revision",
                    "runtime_task",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and sha(folder / "cases" / row["name"] / "scene.xml") == sha(WARE / "scene.xml")
            and read(folder / "physics.json")[row["name"]]
            == read(root / "physics.json")[WARE.name],
            "door baseline",
        )
    record["purpose"].update(
        baseline_paths=[str(root)],
        planned_changes=[
            "Only source episode changes, including its length, odometry, stance and measured hands. Recompute the direct control, then reuse this new tape at the seed's 13 fixed XY resets. Require the same phase audit as the training index. No policy comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "warehouse.stance, direct then frozen I04-0 reset offsets. No prompt."
    )


def bind(folder, record, files):
    if any("transfer_sites" in r for r in record["cases"]):
        match_door(folder, record, files)
    if KEY not in os.environ:
        return
    spec = json.loads(os.environ[KEY])
    path = Path(spec["manifest"])
    require(sha(path) == spec["sha256"], "manifest drift")
    rows = selection(path, spec["code"], spec["first"], spec["count"])
    for src, r in zip(rows, record["cases"], strict=True):
        if spec["code"] in (
            "simple:faucet",
            "simple:balanced",
            "simple:approach",
            "grail:bottle",
            "R02",
        ):
            require(
                r["closure"] == src["cue"]
                and sha(folder / "cases" / r["name"] / "scene.xml") == src["scene_sha"],
                "ranked scene changed",
            )
        require(
            src["selector"].replace(":", "_") == r["name"]
            and all(
                src[k] == r[k]
                for k in (
                    "episode",
                    "raw_sha",
                    "initial_sha",
                    "unshifted_sha"
                    if spec["code"] in ("simple:balanced", "simple:approach")
                    else "body_sha",
                    "hand_sha",
                )
            ),
            "ranked input changed",
        )
    frozen = folder / "selection.json"
    frozen.write_bytes(path.read_bytes())
    require(sha(frozen) == spec["sha256"], "manifest copy")
    files.append(frozen)
    record["source_selection"] = spec
    record["purpose"]["known_confounders"].append(
        "Pre-ranked by source kinematics around the cue. Selected episodes are not a random sample."
    )
    if "FLYWHEEL_FIRST_EXPOSURE" in os.environ:
        from tools.expand import bind as bind_first_exposure

        bind_first_exposure(folder, record, files)


def pending(rows):
    """Avoid repeating audited selections, including re-ranked copies of a manifest."""
    targets = {r["selector"]: r["raw_sha"] for r in rows}
    done = set()
    for file in (ROOT / "experiments").glob("????-??/??/*_humano_replay*/selection.json"):
        batch = file.parent
        if not (batch / "execution_audit.json").is_file():
            continue
        audit = read(batch / "execution_audit.json")
        if not audit["passed"]:
            continue
        for item in read(batch / "experiment.json")["cases"]:
            selector = item["name"].replace("_", ":", 1)
            if targets.get(selector) != item["raw_sha"]:
                continue
            for key, value in read(batch / "contract.sha256").items():
                require(sha(batch / key) == value, "prior contract drift")
            case = batch / "cases" / item["name"]
            require(audit["cases"][item["name"]] == read(case / "done.json"), "prior audit drift")
            done.add(selector)
    return [v["selector"] not in done for v in rows]


def submit(path, code, start, count):
    rows = selection(path, code, start, count)
    spec = dict(manifest=str(path.resolve()), sha256=sha(path), code=code, first=start, count=count)
    subprocess.run(
        [str(HERE / "flywheel"), "run", *[v["selector"] for v in rows]],
        env={**os.environ, KEY: json.dumps(spec)},
        check=True,
    )


def launch(path, code, start, count):
    # A rerun can resume a partially launched list. Keep consecutive ranks together.
    with (HERE / "dojo_batch.py").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = selection(path, code, start, count)
        mask = pending(rows)
        first = None
        for rank, wanted in enumerate([*mask, False], start):
            if wanted and first is None:
                first = rank
            elif not wanted and first is not None:
                submit(path, code, first, rank - first)
                first = None
        if not any(mask):
            print(code, "all selected sources audited, no physics launched")


if __name__ == "__main__":
    cmd, name, *args = sys.argv[1:]
    if cmd == "prepare":
        prepare(Path(name), {code: screen(code) for code in START})
    elif cmd == "run":
        first, n, *codes = args
        for code in codes or START:
            launch(Path(name), code, int(first), int(n))
    else:
        raise SystemExit("prepare MANIFEST | run MANIFEST FIRST COUNT [O03 H01 I04]")
