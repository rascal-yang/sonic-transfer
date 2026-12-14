"""Transfer the certified GRAIL preparation to held-out episodes, using source pose only."""

from pathlib import Path
import tempfile, traceback, json
import numpy as np
import mujoco as mj
from sonic_transfer.common import ROOT, read, require, sha, digest, now
from sonic_transfer.source import model
from sonic_transfer.simulation import robot_overlap
from contact_review import preflight
from grail_retry import intervene
from external import transfer
from adapters import HERE

BASE = ROOT / "experiments/2026-12/14/20261214_0344_humano_replay"
SEED = BASE / "cases/grail_bottled_water_1__000-bend100"
SOURCES = [
    f"{k}__{j:03}"
    for k, n in (("bottled_water_1", 4), ("alcohol_7", 4), ("beer_6", 2))
    for j in range(n, 7 + (k == "alcohol_7"))
]
MANIFEST = HERE / "manifests/grail12.json"


def build(out, key):
    r, q, b, h = transfer(out, "grail_gain75", key, 0.06)
    r.update(
        bend=100,
        grail_batch=True,
        change="bend",
        prediction="Use the same elbow preparation to clear the table edge on new GRAIL motions. Require digit opposition, aligned final height and axis, and low impacts for the full run.",
    )
    r["reference"] += (
        " Right elbow reference -1 rad during preparation, cubic knots 10..34, hold until 45, restore at 65. Same .75 closure and 12 tick width at source cue, origin shifted +6 cm Y. No source tokens."
    )
    intervene(b, h, r)
    return r, q, b, h


def fingerprint(out, r, q, b, h):
    return dict(
        raw_sha=sha(r["raw"]),
        revision=r["revision"],
        initial_sha=digest(q),
        hand_sha=digest(h),
        body_sha=digest(b),
        source_sha=sha(r["grail_data"]),
        scene_sha=sha(out / "scene.xml"),
    )


def screen(dest):
    out = dict(start=now(), seed=str(SEED), cases={})
    for key in SOURCES:
        entry = dict(key=key)
        out["cases"][key] = entry
        try:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                r, q, b, h = build(p, key)
                m = model(p)
                d = mj.MjData(m)
                d.qpos[:] = q
                mj.mj_forward(m, d)
                require(not robot_overlap(m, d), "overlap")
                preflight(m, r, q, b, h)
                entry.update(status="eligible", closure=r["closure"], **fingerprint(p, r, q, b, h))
        except Exception as exc:
            entry.update(status="technical", reason=str(exc), stack=traceback.format_exc())
            if isinstance(exc, ValueError) and str(exc) in (
                "overlap",
                "GRAIL initial",
                "elbow range",
            ):
                entry.update(status="excluded")
        print(key, entry["status"], entry.get("reason", ""), flush=True)
    out.update(end=now())
    with dest.open("x") as f:
        json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    if MANIFEST.exists():
        with tempfile.TemporaryDirectory() as td:
            fresh = Path(td) / MANIFEST.name
            screen(fresh)
            require(read(fresh)["cases"] == read(MANIFEST)["cases"], "GRAIL manifest drift")
            print("Verified", MANIFEST)
    else:
        screen(MANIFEST)


def check(folder, record, files):
    prior = read(SEED / "profile.json")
    old = read(BASE / "experiment.json")
    hashes = read(BASE / "hashes.json")
    audit = read(BASE / "execution_audit.json")
    cert = read(SEED / "try01/replay.json")
    for name, v in read(BASE / "contract.sha256").items():
        require(sha(BASE / name) == v, "GRAIL parent drift")
    files.extend(
        BASE / k
        for k in (
            "hashes.json",
            "experiment.json",
            "contract.sha256",
            "runtime.json",
            "execution_audit.json",
        )
    )
    for file in (
        BASE / "physics.json",
        *[SEED / k for k in ("scene.xml", "input.npz", "reference.npz", "profile.json")],
    ):
        require(sha(file) == hashes[str(file)], "pickup source drift")
        files.append(file)
    files.extend([SEED / "try01/replay.json", SEED / "placement.json", MANIFEST])
    require(
        audit["passed"]
        and audit["cases"][SEED.name]["selected"] == "try01"
        and cert["certified"]
        and all(cert["matched"].values()),
        "GRAIL seed",
    )
    require(
        all(old[k] == record[k] for k in ("budget", "runtime", "control"))
        and all(
            old["physics"][k] == record["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "GRAIL control",
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        r, q, b, h = build(p, prior["source_key"])
        with np.load(SEED / "input.npz") as z:
            require(
                all(np.array_equal(v, z[k]) for k, v in (("initial", q), ("body", b), ("hands", h)))
                and sha(p / "scene.xml") == sha(SEED / "scene.xml"),
                "seed reconstruction",
            )
    manifest = read(MANIFEST)
    rows = record["cases"]
    require(
        [r["source_key"] for r in rows] == SOURCES
        and list(manifest["cases"]) == SOURCES
        and len(set(r["raw_sha"] for r in rows)) == len(SOURCES),
        "GRAIL cohort drift",
    )
    for r in rows:
        p = folder / "cases" / r["name"]
        src = manifest["cases"][r["source_key"]]
        require(
            src["status"] == "eligible"
            and src["raw_sha"] != prior["raw_sha"]
            and all(
                r[k] == prior[k]
                for k in (
                    "source",
                    "task",
                    "revision",
                    "lane",
                    "target",
                    "start_y",
                    "bend",
                    "closure_gain",
                    "ramp_ticks",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                )
            ),
            "GRAIL source",
        )
        with np.load(p / "input.npz") as z:
            values = fingerprint(p, r, z["initial"], z["body"], z["hands"])
            require(
                all(v == src[k] for k, v in values.items()) and src["closure"] == r["closure"],
                "GRAIL screen drift",
            )
        m = model(p)
        require(m.body("payload").mass[0] == 0.1 and m.opt.timestep == 0.005, "GRAIL physics")
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            "Only the GRAIL source episode changes. Use its own post-RL pose, mesh, initial pose, inertia, table, hand event and target. Preserve the 0344 bend100 elbow preparation, robot Y+6 cm, 12 ticks cubic .75 and projected G. 0344 generic hypothesis string referred to stance, actual reference and executed bend100 arrays verified. No cross-source causal comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_batch.build and grail_retry.intervene with no prompt or IK. New token sequence via mode0 at direct execution."
    )
    record["grail_selection"] = dict(manifest=str(MANIFEST), sha256=sha(MANIFEST), keys=SOURCES)
