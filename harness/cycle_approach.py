"""A local wrist detour before intended lid contact. No motor overrides."""

from pathlib import Path
import numpy as np
from sonic_transfer.common import read, require, sha
from sonic_transfer.source import model
from clearance import vertical
from lid_cycle import build as direct, base

parent = base.parent.parent / "14/20261214_0204_humano_replay"


def original(lane):
    require(lane in ("sonic", "heft"), "cycle lane")
    return parent / "cases" / f"loco_{lane}-fine"


def correction(m, b, lane, cm):
    c = original(lane)
    # First non-lid right middle-finger peak observed without the late wall contact.
    p = c / ("try03" if lane == "heft" else "try00") / "result.json"
    ex = read(p)["peak_impacts"]["external"]
    require(
        any(
            u == "right_hand_middle_1_link" and v.startswith("crapper_") for u, v, _ in ex["pairs"]
        ),
        "wrong avoidance region",
    )
    t = ex["tick"]
    end = read(c / "try00/result.json")["first_touch"] - 5
    n = len(b)
    require(cm in (4, 6, 8, 10, 12) and t + 40 < end, "cycle approach scope")
    knots = dict(
        left=[(0, 0), (n - 1, 0)],
        right=[(0, 0), (t - 57, 0), (t - 15, 0.01 * cm), (t + 22, 0.01 * cm), (end, 0), (n - 1, 0)],
    )
    x, log = vertical(m, b, knots, direction=np.array([0.0, -1.0, 0.0]))
    require(
        np.array_equal(b[: t - 56], x[: t - 56])
        and np.array_equal(b[end:], x[end:])
        and np.array_equal(b[:, :29], x[:, :29]),
        "approach scope",
    )
    return x, log


def build(out, lane, cm):
    row, q, b, h = direct(out, lane)
    b, log = correction(model(out), b, lane, cm)
    row.update(
        avoid_cm=cm,
        offline_ik=log,
        prediction="Retract right wrist during approach to avoid early finger contact with fixture and retain a hand-driven lid cycle. Monitor late torso and wrist impacts separately.",
    )
    row["reference"] = row["reference"].replace("No IK or original tokens.", "No original tokens.")
    row["reference"] += (
        f" Offline right arm IK detour world Y -{cm} cm, fixed orientation target, rejoin before lid contact. No online IK."
    )
    return row, q, b, h


def match(folder, record, files):
    from lid_cycle import sites

    require(all("avoid_cm" in r for r in record["cases"]), "separate wrist condition")
    for k, h in read(parent / "contract.sha256").items():
        require(sha(parent / k) == h, "cycle baseline")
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
    require(
        audit["passed"]
        and sha(parent / "physics.json") == frozen[str(parent / "physics.json")]
        and record["budget"] == prev["budget"]
        and prev["control"] == record["control"]
        and prev["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "cycle gates and control",
    )
    for r in record["cases"]:
        old = original(r["lane"])
        new = folder / "cases" / r["name"]
        for f in ("scene.xml", "reference.npz", "input.npz", "profile.json"):
            require(sha(old / f) == frozen[str(old / f)], "anchor input")
            files.append(old / f)
        files.extend(
            old / f
            for f in ("try00/result.json", "try03/result.json", "placement.json", "done.json")
        )
        prior = read(old / "profile.json")
        require(
            not audit["cases"][old.name]["selected"]
            and all(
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
                )
            )
            and read(old / "placement.json")["offsets"][1:] == sites()
            and all(sha(old / k) == sha(new / k) for k in ("scene.xml", "reference.npz"))
            and read(parent / "physics.json")[old.name] == read(folder / "physics.json")[new.name],
            "cycle case",
        )
        with np.load(old / "input.npz") as z, np.load(new / "input.npz") as y:
            expected, log = correction(model(old), z["body"], r["lane"], r["avoid_cm"])
            require(
                np.array_equal(y["body"], expected)
                and np.array_equal(y["hands"], z["hands"])
                and np.array_equal(y["initial"], z["initial"]),
                "wrist reference",
            )
            require(
                np.all(
                    log["right"]["peak_errors_m_rad_and_delta_rad"]
                    < np.array([0.012, 0.06, 0.35 + 1e-6])
                ),
                "wrist residual",
            )
    record["control"]["stage_interfaces"][0].update(
        ik_used=True,
        target_source="Mode0 with measured quaternion and offline right arm wrist IK, rejoin 5 ticks before initial lid contact of matched direct run.",
    )
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only right arm IK reference amplitude on early approach. Smooth world -Y detour around fixture peak (172 SONIC and 244 HEFT). No change to initial state, fingers, root/leg, release timing, nominal orientation, quality or physics gates. Keep same XY list; fixed generated tape per case. Measured contact may shift after rejoin."
        ],
    )
    record["metrics"]["cycle_review"] = prev["metrics"]["cycle_review"]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "cycle_approach.py and clearance.vertical offline correction, no prompt"
    )
