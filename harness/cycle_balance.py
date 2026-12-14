"""Paired late leg reference intervention for the HEFT lid cycle."""

import json
import numpy as np
from clearance import profile
from cycle_approach import build as approach, parent as anchor
from lid_cycle import sites
from sonic_transfer.common import read, require, sha, BODY

parent = anchor.parent / "20261214_0207_humano_replay"
old = parent / "cases/loco_heft-avoid6"


def stabilize(body, pct):
    require(
        pct in (50, 100) and len(body) == 1565 and BODY[12] == "waist_yaw_joint", "leg intervention"
    )
    knots = [(0, 0), (1360, 0), (1420, pct / 100), (1490, pct / 100), (1528, 0), (1564, 0)]
    alpha = profile(len(body), knots)
    x = body.copy()
    legs = body[:, 7:19]
    stance = legs[1320:1361].mean(axis=0)
    x[:, 7:19] += alpha[:, None] * (stance - legs)
    require(
        np.array_equal(x[:1361], body[:1361])
        and np.array_equal(x[1528:], body[1528:])
        and np.array_equal(x[:, 19:], body[:, 19:])
        and np.array_equal(x[:, :7], body[:, :7]),
        "leg scope",
    )
    return x, dict(knots=knots, stance=stance.tolist(), peak_delta_rad=float(abs(x - body).max()))


def build(out, pct):
    r, q, b, h = approach(out, "heft", 6)
    b, plan = stabilize(b, pct)
    r.update(
        stance_pct=pct,
        leg_plan=plan,
        prediction="Attenuating late backward leg motion should reduce torso impact at 1464. Check reopening and other fixture impacts independently.",
    )
    r["reference"] += (
        f" Leg reference blends {pct}% toward mean pose at 1320..1360, smooth 1360..1420, hold to 1490 and rejoin by 1528."
    )
    return r, q, b, h


def match(folder, record, files):
    require(all("stance_pct" in r and r["avoid_cm"] == 6 for r in record["cases"]), "leg cohort")
    for k, h in read(parent / "contract.sha256").items():
        require(sha(parent / k) == h, "cycle baseline contract")
    frozen = read(parent / "hashes.json")
    prev = read(parent / "experiment.json")
    audit = read(parent / "execution_audit.json")
    files.extend(
        parent / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "physics.json",
        )
    )
    files.extend(old / k for k in ("try00/result.json", "placement.json", "done.json"))
    for k in ("scene.xml", "reference.npz", "input.npz", "profile.json"):
        require(sha(old / k) == frozen[str(old / k)], "cycle baseline input")
        files.append(old / k)
    stage = record["control"]["stage_interfaces"][0]
    stage.update(
        ik_used=True,
        target_source="Mode0 with measured quaternion and offline right arm wrist IK, rejoin 5 ticks before initial lid contact of matched direct run.",
    )
    require(
        audit["passed"]
        and not audit["cases"][old.name]["selected"]
        and sha(parent / "physics.json") == frozen[str(parent / "physics.json")]
        and record["budget"] == prev["budget"]
        and prev["control"] == record["control"]
        and prev["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and prev["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and prev["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and read(old / "placement.json")["offsets"][1:] == sites(),
        "paired leg settings",
    )
    prior = read(old / "profile.json")
    for r in record["cases"]:
        new = folder / "cases" / r["name"]
        serialized = read(new / "profile.json")
        require(
            all(
                serialized[k] == prior[k]
                for k in (
                    "lane",
                    "episode",
                    "raw_sha",
                    "revision",
                    "hand_sha",
                    "initial_sha",
                    "ticks",
                    "prefix",
                    "tail",
                    "avoid_cm",
                    "offline_ik",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and all(sha(old / k) == sha(new / k) for k in ("scene.xml", "reference.npz"))
            and read(parent / "physics.json")[old.name] == read(folder / "physics.json")[new.name],
            "paired cycle inputs",
        )
        with np.load(old / "input.npz") as z, np.load(new / "input.npz") as y:
            expected, _ = stabilize(z["body"], r["stance_pct"])
            require(
                np.array_equal(expected, y["body"])
                and np.array_equal(z["hands"], y["hands"])
                and np.array_equal(z["initial"], y["initial"]),
                "leg reference",
            )
    stage["target_source"] += " Offline late leg reference stabilization per leg_plan."
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only late leg reference amplitude at 1361..1527 against HEFT avoid6. Same wrist IK, root, waist, arms, hands, timing, controller, physics, task gates and XY sequence. Additional per-pair external contact reporting."
        ],
    )
    record["metrics"]["cycle_review"] = prev["metrics"]["cycle_review"]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "cycle_balance.stabilize and cycle_approach.correction, no prompt"
    )
