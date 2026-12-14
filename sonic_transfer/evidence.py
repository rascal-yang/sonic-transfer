"""Admission requires a separately executed exact replay. Expansion never exports tokens."""

from pathlib import Path

import numpy as np

from .common import PRE, TAIL, digest, read, require, sha
from .quality import assess
from .source import model

MATCH = (
    "other_force_sha",
    "accepted",
    "physical",
    "quality",
    "initial_sha",
    "motor_sha",
    "integration_sha",
    "token_sha",
    "hand_sha",
    "trace_sha",
    "force_sha",
    "steps",
)
FILES = ("result.json", "plan.json", "replay.json", "commands.npz", "evidence.npz")


def compare(a, b):
    return {k: a[k] == b[k] for k in MATCH}


def load_accepted(root, episode):
    root = Path(root)
    rows = [
        v for v in read(root / "certified.json")["episode_candidates"] if v["episode"] == episode
    ]
    require(len(rows) == 1, "Missing or ambiguous certification")
    row = rows[0]
    case = root / "cases" / str(episode)
    path = case / Path(row["path"]).name
    require(set(FILES) <= set(row["files"]), "Incomplete evidence index")
    for key in FILES:
        require(sha(path / key) == row["files"][key], f"Changed evidence {key}")
    a = read(path / "result.json")
    b = read(path / "replay.json")
    plan = read(path / "plan.json")
    require(
        b["certified"]
        and all(compare(a, b).values())
        and b["matched"] == compare(a, b)
        and b["accepted"],
        "Invalid replay",
    )
    with (
        np.load(path / "commands.npz", allow_pickle=False) as z,
        np.load(path / "evidence.npz", allow_pickle=False) as v,
    ):
        data = dict(v)
        for array, key in [
            ("initial", "initial_sha"),
            ("hands", "hand_sha"),
            ("tokens", "token_sha"),
        ]:
            require(digest(z[array]) == a[key], f"Mismatch {array}")
        q = z["initial"]
        hands = z["hands"]
        require(
            z["tokens"].shape == (a["expected"], 64) and hands.shape == (a["expected"], 14),
            "Bad tape dimensions",
        )
    for name, key in [("qpos", "trace_sha"), ("forces", "force_sha"), ("other", "other_force_sha")]:
        require(digest(data[name]) == a[key], f"Mismatch {name}")
    require(
        digest(data["body"]) == plan["body_sha"] and data["body"].shape == (a["expected"] + 1, 36),
        "Bad reference",
    )
    assess(model(case), a, data)
    require(
        a["accepted"] and a["metrics"] == b["metrics"] and a["settle"] == b["settle"],
        "Quality check failed",
    )
    n = len(hands)
    return dict(
        hz=50,
        initial=q,
        body_reference=data["body"],
        finger_targets=hands,
        executed_qpos=data["qpos"],
        wrists_right=data["wrist"][:, :7],
        tips=data["tips"],
        object_pose=data["qpos"][:, 50:57],
        source_interval=[PRE, n - TAIL],
        shift_m=row["shift_m"],
        settling=a["settle"],
        quality=a["metrics"],
        scene=str(case / "scene.xml"),
        forces_200hz=data["forces"],
        other_200hz=data["other"],
    )
