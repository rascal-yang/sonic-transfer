"""Continue paired XY search from audited, failed retargets. Never load old token tapes."""

from pathlib import Path
import shutil, json
import numpy as np
from sonic_transfer.common import ROOT, read, require, sha

day = ROOT / "experiments/2026-12/14"
# cm relative to the direct execution's measured unshifted G projection
marker = [
    (-3, 2),
    (-3, 3),
    (-3, 1),
    (-3, 0),
    (-3, 4),
    (-2, 1),
    (-2, 0),
    (-4, 2),
    (-4, 3),
    (-4, 1),
    (-3, -1),
    (-3, -2),
    (-3, -3),
]
origins = {
    "R02-32-extend": (
        "0542",
        "dojo_R02-32-bar",
        [
            (-2, 1),
            (-1, 2),
            (-2, 2),
            (-2, -1),
            (-3, 0),
            (-3, 1),
            (-3, 2),
            (-1, 3),
            (-2, 3),
            (-3, -1),
            (-4, 0),
            (-4, 1),
            (-4, 2),
        ],
        "Extend the measured bar projection near try09, looking for lower grip and low external loading under fixed controls.",
    ),
    "R02-9-near": (
        "0537",
        "dojo_R02-9",
        [
            (x, y)
            for x, y in [
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (2, 0),
                (1, -1),
                (1, 1),
                (-1, -1),
                (-1, 1),
                (3, 0),
                (2, -1),
                (2, 1),
                (4, 0),
            ]
        ],
        "Contact already occurs at authored reset. Search its XY neighborhood to reduce basket-elbow impact, keeping the handle target, fixed tape, task and motion gates.",
    ),
    "R02-0-back": (
        "0535",
        "dojo_R02-0",
        [(-x, 0) for x in (10, 9, 11, 8, 12, 7, 13, 6, 14, 5, 15, 4, 16)],
        "Increasing robot standoff along the grip axis can clear the ankle from the counter while retaining handle contact and terminal stability.",
    ),
    "H01-8-clearance": (
        "0151",
        "dojo_H01-8-transfer",
        [
            (0, -3),
            (0, -4),
            (1, -1),
            (1, -2),
            (1, -3),
            (1, -4),
            (2, -1),
            (2, -2),
            (2, -3),
            (2, -4),
            (3, -1),
            (3, -2),
            (3, -3),
        ],
        "Move the base away from the table and shift negative Y for clearance of the left elbow without disturbing an upright grasp.",
    ),
    "H01-5-clearance": (
        "0151",
        "dojo_H01-5-transfer",
        [(i, -1) for i in range(1, 14)],
        "Increase standoff at fixed G minus 1 cm Y to avoid hip and pelvis impacts with the table. Check bilateral terminal hold and tilt.",
    ),
    "H01-7-yaw35-lateral": (
        "0142",
        "dojo_H01-7-yaw35-center",
        [
            (-3, -1),
            (-2, -1),
            (-3, -2),
            (-2, -2),
            (-4, -1),
            (-1, -1),
            (-4, -2),
            (-1, -2),
            (-3, -3),
            (-2, -3),
            (0, -1),
            (0, -2),
            (-5, -1),
        ],
        "Reduce early left wrist and elbow contact by shifting the robot to negative Y at the previously upright grasps, while retaining grip, clearance and carton attitude.",
    ),
    "H01-7-yaw35-center": (
        "0140",
        "dojo_H01-7-yaw35",
        [(-i, 0) for i in range(13)],
        "Moving the grasp nearer the center of mass may limit pitch and wrist collision relative to the positive standoff sweep.",
    ),
    "O03-7-clear24-grip": (
        "0101",
        "dojo_O03-7-clear24",
        marker,
        "Move the pen toward the distal fingers, retaining positive axial displacement and a fixed tape. Check opposition and terminal clearance.",
    ),
    "H01-7-in3-spacing": (
        "0059",
        "dojo_H01-7-in3",
        [(i, 0) for i in range(3, 16)],
        "Increase the robot's standoff to separate wrist and forearm from carton, checking whether hand contact persists at lift.",
    ),
}


def anchor(key):
    t, name, _, _ = origins[key]
    return day / f"20261214_{t}_humano_replay/cases" / name


def build(out, key):
    src = anchor(key)
    row = read(src / "profile.json")
    for filename in ("scene.xml", "reference.npz"):
        shutil.copyfile(src / filename, out / filename)
    row.update(placement_branch=key, prediction=origins[key][3])
    row["reference"] += (
        " Re-encode original input reference, require exact reconstruction, continue G only."
    )
    with np.load(src / "input.npz") as z:
        return row, z["initial"], z["body"], z["hands"]


def projected(key):
    prev = read(anchor(key) / "placement.json")
    if key in ("H01-8-clearance", "H01-5-clearance"):
        return np.array(prev["offsets"][1]) + [0.03, 0.01]
    if key == "H01-7-yaw35-center":
        return np.array(prev["offsets"][1]) - [0.03, 0]
    return np.array(prev["offsets"][1]) - ([0, 0.03] if key.startswith("O03") else [0, 0])


def sites(key, delta, actual):
    prev = anchor(key)
    original = read(prev / "try00/result.json")
    require(
        actual["status"] == "complete"
        and all(
            original[k] == actual[k]
            for k in (
                "token_sha",
                "hand_sha",
                "motor_sha",
                "initial_sha",
                "trace_sha",
                "velocity_sha",
                "force_sha",
                "integration_sha",
                "steps",
                "flags",
                "quality",
                "physical",
            )
        ),
        "direct reconstruction drift",
    )
    require(np.allclose(projected(key), delta, atol=1e-14, rtol=0), "measured center drift")
    center = np.zeros(2) if key == "R02-9-near" else np.array(delta)
    xy = center + 0.01 * np.asarray(origins[key][2])
    prev_xy = np.asarray(read(prev / "placement.json")["offsets"])
    require(
        len(np.unique(xy, axis=0)) == len(xy) == 13
        and np.linalg.norm(xy[:, None] - prev_xy, axis=2).min() > 0.0099,
        "site overlap",
    )
    return xy.tolist()


def check(folder, record, files):
    (r,) = record["cases"]
    key = r["placement_branch"]
    old = anchor(key)
    src = old.parents[1]
    for file, h in read(src / "contract.sha256").items():
        require(sha(src / file) == h, "parent contract")
    frozen = read(src / "hashes.json")
    base = read(src / "experiment.json")
    current = folder / "cases" / r["name"]
    prior = read(old / "profile.json")
    audit = read(src / "execution_audit.json")
    files.extend(
        src / k
        for k in ("hashes.json", "contract.sha256", "experiment.json", "execution_audit.json")
    )
    files.extend(old / k for k in ("placement.json", "try00/result.json", "done.json"))
    files.extend(sorted(old.glob("try*/result.json")))
    for p in [
        src / "physics.json",
        old / "input.npz",
        old / "profile.json",
        old / "scene.xml",
        old / "reference.npz",
    ]:
        require(sha(p) == frozen[str(p)], "parent inputs")
        files.append(p)
    require(
        audit["passed"]
        and audit["cases"][old.name] == read(old / "done.json")
        and not audit["cases"][old.name]["selected"]
        and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["budget"] == record["budget"]
        and base["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and base["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and read(src / "physics.json")[old.name] == read(folder / "physics.json")[current.name]
        and all(sha(old / f) == sha(current / f) for f in ("scene.xml", "reference.npz"))
        and all(
            prior[k] == r[k]
            for k in (
                "source",
                "code",
                "task",
                "episode",
                "raw_sha",
                "body_sha",
                "hand_sha",
                "initial_sha",
                "ticks",
                "prefix",
                "tail",
                "revision",
                "source_token_copy",
                "source_token_mix",
            )
        ),
        "paired XY",
    )
    original = read(old / "try00/result.json")
    require(read(old / "placement.json")["parent"] == original["trace_sha"], "no direct evidence")
    sites(key, projected(key), original)
    record["control"] = base["control"]
    record["metrics"] = base["metrics"]
    origin_label = "authored direct reset" if key == "R02-9-near" else "unshifted measured G center"
    record["purpose"].update(
        baseline_paths=[str(src)],
        hypothesis=origins[key][3],
        planned_changes=[
            f"Only additional XY sites in cm from {origin_label} {origins[key][2]}. Robot shift on H01/R02, pen shift on O03. Direct mode0 must reproduce failed command and state hashes. New search budget only, identical gates, controller, fingers, physical configuration."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "Frozen parent input references then placement_refine.py. No prompt."
    )
