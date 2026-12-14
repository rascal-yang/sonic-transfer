"""Post-release retreat paired with pad85. Use its actual frozen controller and scene."""

import numpy as np
from clearance import vertical
from mobile import targets, scheduled
from openhlm_pad import BASE, build as pad
from sonic_transfer.source import model
from sonic_transfer.common import require, read, sha, digest
from pathlib import Path

ROOT = BASE.parent / "20261214_0600_humano_replay_03"
PARENT = ROOT / "cases/openhlm_redcan-32-pad85"


def retreat(m, row, body, mm):
    j = 65 + row["release"]
    axis = row.get("withdraw_axis", "vertical")
    require(axis in ("vertical", "out"), "withdrawal axis")
    # Horizontal retreat from the thumb-side wall, keeping a component along the palm.
    direction = np.array([0.8, -0.6, 0.0] if axis == "out" else [0.0, 0.0, 1.0])
    distance = mm / 1000
    end = len(body) - 1
    knots = dict(
        left=[(0, 0), (end, 0)],
        right=[(0, 0), (j + 4, 0), (j + 34, distance), (j + 55, distance), (j + 98, 0), (end, 0)],
    )
    return vertical(m, body, knots, direction=direction)


def build(out, mm, axis="vertical"):
    r, q, b, h = pad(out, 0.85)
    m = model(out)
    r["withdraw_axis"] = axis
    b, log = retreat(m, r, b, mm)
    r.update(
        withdraw_mm=mm,
        retreat=log,
        local_sha=digest(targets(m, b)),
        reference=r["reference"] + " Right wrist vertical clearance after release only.",
        prediction="Raising the right wrist after release may avoid contact with the deposited can while retaining arm and wrist fidelity.",
    )
    if axis == "out":
        r.update(
            reference=r["reference"].replace(
                "vertical clearance", "horizontal clearance along world (0.8,-0.6,0)"
            ),
            prediction="Withdraw along the horizontal palm direction to separate the thumb from the can after release, preserving pickup and deposition.",
        )
    return r, q, b, h


def freeze(folder, record, files):
    from tools.precision import LIMITS

    for k, h in read(ROOT / "contract.sha256").items():
        require(sha(ROOT / k) == h, "pad85 drift")
    parent = read(ROOT / "experiment.json")
    prior = read(PARENT / "profile.json")
    frozen = read(ROOT / "hashes.json")
    audit = read(ROOT / "execution_audit.json")
    require(
        audit["passed"] and audit["cases"][PARENT.name]["reason"] == "exhausted", "pad85 control"
    )
    files.extend(
        ROOT / k
        for k in (
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
            "runtime.json",
            "experiment.json",
        )
    )
    files.append(PARENT / "try00/result.json")
    for p in [
        ROOT / "physics.json",
        *(PARENT / k for k in ("scene.xml", "reference.npz", "input.npz", "profile.json")),
        *(
            Path(__file__).parent / "tools" / (k + ".py")
            for k in ("precision", "dataset", "training")
        ),
    ]:
        require(sha(p) == frozen[str(p)], "frozen pairing " + str(p))
        files.append(p)
    for p in frozen:
        if "0259_humano_replay/cases/openhlm_redcan-32-register" in p:
            require(sha(Path(p)) == frozen[p], "registration")
            files.append(Path(p))
    stage = record["control"]["stage_interfaces"][0]
    stage.update(
        {
            k: parent["control"]["stage_interfaces"][0][k]
            for k in ("ik_used", "target_source", "lower_body_interface")
        }
    )
    require(
        parent["control"] == record["control"]
        and parent["runtime"] == record["runtime"]
        and all(
            record["physics"][k] == parent["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "pad85 pairing",
    )
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        require(
            all(sha(c / k) == sha(PARENT / k) for k in ("scene.xml", "reference.npz"))
            and read(folder / "physics.json")[c.name] == read(ROOT / "physics.json")[PARENT.name],
            "fixed scene and physics",
        )
        require(
            all(
                np.array_equal(r[k], prior[k])
                for k in (
                    "closure",
                    "release",
                    "mobile",
                    "ticks",
                    "pad_gain",
                    "source_key",
                    "raw_sha",
                    "pad_xy",
                    "object_start",
                    "hand_sha",
                    "initial_sha",
                    "source_token_copy",
                    "source_token_mix",
                    "proxy",
                )
            )
            and r["proxy"],
            "pad85 profile",
        )
        with np.load(PARENT / "input.npz") as before, np.load(c / "input.npz") as after:
            m = model(c)
            b = before["body"]
            expected, _ = retreat(m, r, b, r["withdraw_mm"])
            j = 65 + r["release"]
            require(
                all(np.array_equal(before[k], after[k]) for k in ("initial", "hands"))
                and np.array_equal(after["body"], expected)
                and np.array_equal(expected[:, :-7], b[:, :-7])
                and np.array_equal(expected[: j + 5], b[: j + 5])
                and np.array_equal(expected[j + 98 :], b[j + 98 :])
                and digest(targets(m, expected)) == r["local_sha"],
                "post-release right arm only",
            )
        record["budget"]["feedback_calls"] = (
            str(len(scheduled(r["mobile"], r["ticks"])))
            + " PLAN calls per complete direct episode, none in XY placement or certification."
        )
        require(record["budget"] == parent["budget"], "budget")
    record["metrics"]["pad_review"] = parent["metrics"]["pad_review"]
    require(record["metrics"]["pad_review"]["limits"] == LIMITS, "screen drift")
    axes = {r["withdraw_axis"] for r in record["cases"]}
    require(len(axes) == 1, "one retreat direction per amplitude sweep")
    axis = "horizontal along world (0.8,-0.6,0)" if axes == {"out"} else "vertical"
    record["purpose"].update(
        baseline_paths=[str(PARENT)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            f"Only added {axis} clearance amplitude in right wrist target during release+5..97. Decoder preview may change earlier execution. Same fingertips, reset, controller, XY search and acceptance. Split existing release diagnostic without changing its predicate. Review only."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "openhlm_retreat.retreat, mobile.Mobile, runner.proposals"
    )
