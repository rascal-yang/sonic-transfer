"""I04 held-out source transfer under the verified 47-fingers50 procedure."""

import tempfile
from pathlib import Path
import numpy as np
from tools.door_fingers import apply_hand, OUT, BASE as TRIAL
from dynamics_guard import verify_input
from sonic_transfer.common import read, sha, require
from tools.precision import LIMITS

BASE = TRIAL.with_name("20261214_0704_humano_replay")
ANCHOR = BASE / "cases/dojo_I04-47-fingers50"
PREVIOUS = BASE.with_name("20261214_0321_humano_replay")


def cohort():
    prior = {
        r["raw_sha"]
        for root in [TRIAL, PREVIOUS]
        for r in read(root / "experiment.json")["cases"]
        if r["task"] == "warehouse"
    }
    rows = read(OUT)["rows"]
    return sorted(
        (
            x
            for x in rows
            if x["eligible"]
            and "distance" in x
            and x["episode"] >= 12
            and x["raw_sha"] not in prior
            and x["end"][1] > 6
        ),
        key=lambda x: (x["distance"], x["episode"]),
    )


def build(out, ep):
    (rank,) = [i for i, x in enumerate(cohort(), 1) if x["episode"] == ep]
    row, q, b, h = apply_hand(out, ep, 50)
    row.update(
        guided_door=True,
        source_rank=rank,
        prediction="Transfer the fixed right-hand rule to other I04 episodes with predicted passage beyond the door. Preserve phase and whole-body gates.",
    )
    return row, q, b, h


def freeze(folder, record, files):
    for root in (BASE, TRIAL, PREVIOUS):
        for k, v in read(root / "contract.sha256").items():
            require(sha(root / k) == v, "door contract")
        require(read(root / "execution_audit.json")["passed"], "historical audit")
        files.extend(
            root / k
            for k in ("contract.sha256", "experiment.json", "execution_audit.json", "hashes.json")
        )
    top = read(BASE / "experiment.json")
    frozen = read(BASE / "hashes.json")
    proof = ANCHOR / "try00/replay.json"
    a = read(proof)
    require(
        a["certified"]
        and a["exact"]
        and all(a["matched"].values())
        and not a["door_fidelity"]["flags"]
        and not a["handle_phase"]["warnings"],
        "seed",
    )
    files.append(proof)
    here = Path(__file__).parent
    files.extend([Path(__file__), here / "door_fingers.py"])
    for path in [
        OUT,
        BASE / "physics.json",
        *(ANCHOR / k for k in ("scene.xml", "profile.json", "input.npz", "reference.npz")),
        *(
            here / k
            for k in (
                "door_candidates.py",
                "washer_refine.py",
                "precision.py",
                "review_warehouse.py",
            )
        ),
        *(here.parent / k for k in ("dynamics.py", "warehouse.py", "gates.py", "dojo_screen.py")),
    ]:
        verify_input(path, frozen, BASE, record, files)
        files.append(path)
    with tempfile.TemporaryDirectory() as tmp, np.load(ANCHOR / "input.npz") as z:
        _, q, b, h = apply_hand(Path(tmp), 47, 50)
        require(
            all(np.array_equal(z[k], v) for k, v in (("body", b), ("initial", q), ("hands", h)))
            and sha(Path(tmp) / "scene.xml") == sha(ANCHOR / "scene.xml")
            and sha(Path(tmp) / "reference.npz") == sha(ANCHOR / "reference.npz"),
            "seed reconstruction",
        )
    record["metrics"]["bilateral"] = top["metrics"]["bilateral"]
    require(
        top["metrics"]["bilateral"]["limits"] == LIMITS
        and all(top[k] == record[k] for k in ("metrics", "budget", "runtime", "control"))
        and all(
            top["physics"][k] == record["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters", "factory")
        ),
        "same settings",
    )
    options = cohort()
    for row in record["cases"]:
        src = options[row["source_rank"] - 1]
        require(
            src["raw_sha"] == row["raw_sha"]
            and row["guided_door"]
            and row["door_finger_weight"] == 0.5
            and row["transfer_sites"] == read(ANCHOR / "profile.json")["transfer_sites"]
            and read(folder / "physics.json")[row["name"]]
            == read(BASE / "physics.json")[ANCHOR.name],
            "new source only",
        )
    record["purpose"].update(
        baseline_paths=[str(ANCHOR)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only source episode, its derived pose, odometry, duration, stance and hands. Exclude previously tested transfer sources. Rank by closure and crossing estimates with projected terminal Y>6.0m. Frozen .5 right-hand correction and 13 reset offsets. Same controller and strict gates. No copied tokens or prompt. Coverage only."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.door_general.cohort, tools.door_fingers.apply_hand, warehouse.stance"
    )
