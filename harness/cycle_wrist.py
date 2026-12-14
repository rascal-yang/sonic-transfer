"""Phase-local wrist repair on top of the certified fixture configuration."""

import json
import numpy as np
from clearance import vertical
from cycle_fixture import build as stable, origin
from sonic_transfer.common import read, require, sha
from sonic_transfer.source import model
from lid_cycle import sites

parent = origin("heft").parents[2] / "20261214_0217_humano_replay"
old = parent / "cases/loco_heft-stable"


def raise_wrist(m, body, cm):
    # Include onset at a nearby standing position. Both peaks are on the same fixture.
    first = read(old / "try02/result.json")["peak_impacts"]["external"]
    second = read(old / "try00/result.json")["peak_impacts"]["external"]
    require(
        first["pairs"][0][0] == "right_hand_middle_0_link"
        and second["pairs"][0][0] == "right_wrist_yaw_link"
        and first["pairs"][0][1] == second["pairs"][0][1]
        and cm in (3, 5),
        "fixture events",
    )
    a, b = first["tick"], second["tick"]
    end = len(body) - 1
    knots = dict(
        left=[(0, 0), (end, 0)],
        right=[
            (0, 0),
            (a - 58, 0),
            (a - 15, cm * 0.01),
            (b + 24, cm * 0.01),
            (b + 80, 0),
            (end, 0),
        ],
    )
    x, log = vertical(m, body, knots, direction=np.array([0.0, 0.0, 1.0]))
    require(
        np.array_equal(body[:, :29], x[:, :29])
        and np.array_equal(x[: a - 57], body[: a - 57])
        and np.array_equal(x[b + 80 :], body[b + 80 :]),
        "passive joints",
    )
    return x, log


def build(out, cm):
    r, q, b, h = stable(out, "heft")
    x, log = raise_wrist(model(out), b, cm)
    r.update(
        lift_wrist_cm=cm,
        lift_ik=log,
        prediction="Raise right wrist above the tank before and during lid contact. Require closure, reopening and low impacts at the same site.",
    )
    r["reference"] += (
        f" Right arm offline IK wrist +Z {cm}cm between early finger and wrist impacts on tank, fixed orientation target."
    )
    return r, q, x, h


def match(folder, record, files):
    require(all("lift_wrist_cm" in r for r in record["cases"]), "separate wrist repair cohort")
    for k, h in read(parent / "contract.sha256").items():
        require(sha(parent / k) == h, "baseline contract")
    prev = read(parent / "experiment.json")
    frozen = read(parent / "hashes.json")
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
    files.extend(
        old / k for k in ("try00/result.json", "try02/result.json", "placement.json", "done.json")
    )
    for k in ("scene.xml", "reference.npz", "input.npz", "profile.json"):
        require(sha(old / k) == frozen[str(old / k)], "paired input")
        files.append(old / k)
    ctrl = record["control"]["stage_interfaces"][0]
    ctrl.update(
        ik_used=True,
        target_source="Mode0 with measured quaternion and offline right arm wrist IK, rejoin 5 ticks before initial lid contact of matched direct run.",
    )
    require(
        read(parent / "execution_audit.json")["passed"]
        and not read(old / "done.json")["selected"]
        and sha(parent / "physics.json") == frozen[str(parent / "physics.json")]
        and prev["budget"] == record["budget"]
        and prev["control"] == record["control"]
        and prev["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and prev["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and prev["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and read(old / "placement.json")["offsets"][1:] == sites(),
        "paired status and gates",
    )
    prior = read(old / "profile.json")
    for r in record["cases"]:
        new = folder / "cases" / r["name"]
        require(
            all(
                r[k] == prior[k]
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
                    "hinge_profile",
                )
            )
            and all(sha(old / k) == sha(new / k) for k in ("scene.xml", "reference.npz"))
            and read(parent / "physics.json")[old.name] == read(folder / "physics.json")[new.name],
            "case",
        )
        with np.load(old / "input.npz") as z, np.load(new / "input.npz") as y:
            expected, log = raise_wrist(model(old), z["body"], r["lift_wrist_cm"])
            require(
                np.array_equal(expected, y["body"])
                and np.array_equal(z["initial"], y["initial"])
                and np.array_equal(z["hands"], y["hands"])
                and np.all(
                    log["right"]["peak_errors_m_rad_and_delta_rad"]
                    < np.array([0.012, 0.06, 0.350001])
                ),
                "wrist correction",
            )
    ctrl.update(
        target_source="Mode0 with measured quaternion, offline right wrist approach retraction and additional +Z clearance at tank. No online IK."
    )
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Change only the right wrist vertical reference amplitude in the 220..418 window over stable HEFT. No change to legs, waist, left arm, fingers, root, fixture, control interface, timing, thresholds or placement list."
        ],
    )
    record["physics"]["hinge_runtime"] = prev["physics"]["hinge_runtime"]
    record["metrics"]["cycle_review"] = prev["metrics"]["cycle_review"]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "cycle_wrist.raise_wrist applied to cycle_fixture.build, no prompt"
    )
