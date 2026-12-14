"""Recover early right-hand collisions without changing any grasp targets or events."""

import numpy as np
from grail_batch import build as fixed, ROOT, read, require, sha, MANIFEST
from tools.grail_clearance import offsets
from sonic_transfer.common import BODY
from sonic_transfer.source import model

BASE = ROOT / "experiments/2026-12/14/20261214_0348_humano_replay"


def previous(key):
    return BASE / "cases" / ("grail_" + key + "-prep")


def build(out, key, amount):
    require(amount in (24, 32), "shoulder roll amplitude")
    r, q, b, h = fixed(out, key)
    r.pop("grail_batch")
    b = offsets(b, "right", amount * 0.01)
    r.update(
        roll_prep=amount,
        change="roll",
        prediction="Clear early hand-hip or hand-table contact by moving the right arm out. Monitor grip impulse, path error and tilt independently.",
    )
    r["reference"] += (
        f" Also right shoulder roll -{amount * 0.01:.2f} rad cubic ticks 24..44, hold to 65, restore by 82. First 17 source ticks in ramp, source posture for quality evaluation unchanged."
    )
    return r, q, b, h


def check(folder, record, files):
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "GRAIL cohort contract")
    old = read(BASE / "experiment.json")
    frozen = read(BASE / "hashes.json")
    audit = read(BASE / "execution_audit.json")
    require(
        audit["passed"]
        and all(old[k] == record[k] for k in ("control", "budget", "runtime"))
        and all(
            old["physics"][k] == record["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "parent settings",
    )
    files.extend(
        BASE / k
        for k in (
            "runtime.json",
            "experiment.json",
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
        )
    )
    for r in record["cases"]:
        prev = previous(r["source_key"])
        cur = folder / "cases" / r["name"]
        done = read(prev / "done.json")
        prior = read(prev / "profile.json")
        direct = read(prev / "try00/result.json")
        require(
            done == audit["cases"][prev.name] and not done["selected"] and done["attempts"] == 14,
            "parent attempts",
        )
        evidence = direct["peak_impacts"]["self"]
        require(
            evidence["tick"] < 65
            and any(
                set(g[:2]) == {"right_hand_thumb_2_link", "right_hip_roll_link"}
                for g in evidence["pairs"]
            ),
            "missing right hip contact",
        )
        files.extend([prev / "try00/result.json", prev / "done.json"])
        for f in [
            BASE / "physics.json",
            MANIFEST,
            *[prev / k for k in ("input.npz", "profile.json", "reference.npz", "scene.xml")],
        ]:
            require(sha(f) == frozen[str(f)], "source drift")
            files.append(f)
        require(
            all(
                prior[k] == r[k]
                for k in (
                    "raw_sha",
                    "hand_sha",
                    "initial_sha",
                    "start_y",
                    "closure",
                    "bend",
                    "closure_gain",
                    "ramp_ticks",
                    "source_token_copy",
                    "source_token_mix",
                    "ticks",
                    "revision",
                    "prefix",
                    "tail",
                    "lane",
                    "source_end_z",
                )
            )
            and sha(cur / "scene.xml") == sha(prev / "scene.xml")
            and read(folder / "physics.json")[cur.name] == read(BASE / "physics.json")[prev.name],
            "controls",
        )
        m = model(cur)
        j = 7 + BODY.index("right_shoulder_roll_joint")
        lo, hi = m.jnt_range[m.joint("right_shoulder_roll_joint").id]
        for name in ("reference.npz", "input.npz"):
            with np.load(prev / name) as z, np.load(cur / name) as actual:
                exp = dict(z)
                if name == "input.npz":
                    exp["body"] = offsets(z["body"], "right", r["roll_prep"] * 0.01)
                    require(
                        np.all((exp["body"][:, j] >= lo) & (exp["body"][:, j] <= hi))
                        and np.array_equal(exp["body"][82:], z["body"][82:]),
                        "shoulder scope",
                    )
                require(
                    z.files == actual.files
                    and all(np.array_equal(v, actual[k]) for k, v in exp.items()),
                    "reference",
                )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only right shoulder roll reference amplitude relative to each 0348 direct case. 24..44 ramp, held to 65 and restored by tick 82, including first 17 source ticks. No change to source scoring, start, elbow, hands, timing, decoder or physical gates. Recompute G sites independently. No cross-demo comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_shoulder and grail_clearance.offsets. No IK, no source latents."
    )
