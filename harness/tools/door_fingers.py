"""Paired I04 trials changing only the submitted right hand reference."""

from pathlib import Path
from dynamics_guard import verify_input
import numpy as np
from tools.washer_refine import adjusted
from tools.door_candidates import OUT
from dojo_screen import door
from sonic_transfer.source import model
from sonic_transfer.common import ROOT, read, sha, require
from tools.precision import LIMITS

BASE = ROOT / "experiments/2026-12/14/20261214_0700_humano_replay"


def build(out, ep, pct):
    require(ep in (46, 47, 48, 49) and pct in (35, 50, 65, 80), "I04 cohort")
    return apply_hand(out, ep, pct)


def apply_hand(out, ep, pct):
    row, q, b, h = door(out, ep)
    with np.load(out / "reference.npz") as ref:
        measured = ref["measured"]
        deviation = np.percentile(
            np.sqrt(np.mean((h[65:-35] - measured).reshape(len(measured), 2, 7) ** 2, axis=2)),
            95,
            axis=0,
        )
        require(deviation[0] < 0.4 < deviation[1], "right hand only")
        fixed = adjusted(model(out), h, measured, 1, pct / 100)
    row.update(
        door_finger_weight=pct / 100,
        source_command_p95_rad=deviation,
        prediction="Reduce the right-hand posture gap while retaining loaded lever contact through closure, complete passage and stable finish.",
    )
    row["reference"] += (
        " Right hand toward measured same-frame angles, cubic introduction during preparation and final hold. Strict bilateral fidelity veto on new variants."
    )
    return row, q, b, fixed


def freeze(folder, record, files):
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "door contract")
    parent = read(BASE / "experiment.json")
    frozen = read(BASE / "hashes.json")
    a = read(BASE / "execution_audit.json")
    require(
        a["passed"]
        and all(parent[k] == record[k] for k in ("runtime", "control", "budget", "metrics"))
        and all(
            parent["physics"][k] == record["physics"][k]
            for k in ("pd_parameters", "acceptance_thresholds", "factory")
        ),
        "I04 setup",
    )
    files.extend(
        BASE / k
        for k in ("contract.sha256", "experiment.json", "execution_audit.json", "hashes.json")
    )
    files.extend(
        Path(__file__).parent / k
        for k in ("washer_refine.py", "door_fingers.py", "precision.py", "door_candidates.py")
    )
    files.append(OUT)
    require(
        read(OUT)["implementation"] == sha(Path(__file__).parent / "door_candidates.py"),
        "source screen",
    )
    require(len({r["door_finger_weight"] for r in record["cases"]}) == 1, "single blend")
    for r in record["cases"]:
        p = BASE / "cases" / f"dojo_I04-{r['episode']}-transfer"
        c = folder / "cases" / r["name"]
        for f in [
            BASE / "physics.json",
            *(p / k for k in ("profile.json", "input.npz", "reference.npz", "scene.xml")),
            *(
                Path(__file__).parents[1] / k
                for k in ("warehouse.py", "dynamics.py", "gates.py", "tools/review_warehouse.py")
            ),
        ]:
            verify_input(f, frozen, BASE, record, files)
            files.append(f)
        spec = read(c / "profile.json")
        source = read(OUT)["rows"][r["episode"]]
        require(
            source["eligible"]
            and source["raw_sha"] == spec["raw_sha"]
            and a["cases"][p.name]["attempts"] > 0
            and all(
                v == spec[k]
                for k, v in read(p / "profile.json").items()
                if k not in ("planning_s", "name", "reference", "hand_sha", "prediction")
            )
            and read(BASE / "physics.json")[p.name] == read(folder / "physics.json")[c.name]
            and all(sha(c / k) == sha(p / k) for k in ("scene.xml", "reference.npz")),
            "door parent",
        )
        files.extend(p.glob("try*/result.json"))
        with (
            np.load(c / "input.npz") as new,
            np.load(p / "input.npz") as old,
            np.load(p / "reference.npz") as ref,
        ):
            expected = adjusted(model(c), old["hands"], ref["measured"], 1, r["door_finger_weight"])
            require(
                all(np.array_equal(new[k], old[k]) for k in ("body", "initial"))
                and np.array_equal(new["hands"], expected)
                and np.array_equal(new["hands"][:, :7], old["hands"][:, :7]),
                "single hand",
            )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only right hand targets relative to the corresponding I04-*-transfer. Toward measured angles clipped to joint ranges with door_finger_weight. Cubic ramp over ticks 0..65 then constant coefficient, hold final measurement. Same stance and 13 fixed reset offsets, pose, command timing, task and physical gates. Additional bilateral motion veto may extend search. Match direct resets first. No source latent."
        ],
    )
    record["metrics"]["bilateral"] = dict(
        limits=LIMITS,
        window="All source frames at 50Hz, both wrist poses relative to pelvis and each side's arm and hand joints.",
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.door_fingers, tools.washer_refine.adjusted, dojo_screen.door"
    )
