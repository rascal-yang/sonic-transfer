"""Refine only the left arm from a certified source-clock replay, keeping task gates."""

from pathlib import Path
import json, shutil
import numpy as np
from scipy.ndimage import gaussian_filter1d
from bag import parent_case, probe
from mobile import targets
from clearance import profile
from sonic_transfer.common import BODY, indices, sha, digest, require, read, save
from sonic_transfer.source import model
from tools.precision import features, aggregate, flags

PARENT = "20261214_0128_humano_replay/cases/bag_settle45"
BASE = parent_case(dict(parent=PARENT))
TRIAL = BASE / "try11"
ARM = slice(22, 29)


def plan(m, b, row, gain, deposit=False):
    with np.load(BASE / "reference.npz") as z, np.load(TRIAL / "frames.npz") as f:
        src = z["pose"]
        x = f["qpos"]
    r = read(TRIAL / "replay.json")
    require(
        r["certified"]
        and r["exact"]
        and all(r["matched"].values())
        and r["integration_sha"] == read(TRIAL / "result.json")["integration_sha"]
        and r["trace_sha"] == digest(x)
        and row["prefix"] == 65
        and gain in (10, 25, 40, 55),
        "missing replay",
    )
    e = row["events"]
    start = e["anchor"] - 111
    end = e["release"] + 95
    require(
        len(src) + 101 == len(b) == len(x) and start > 65 and end < 65 + len(src),
        "correction window",
    )
    # Recompute from the source and measured angles. No controller output is read.
    j = indices(m, BODY)[15:22]
    err = src[:, ARM] - x[65 : 65 + len(src), j]
    wave = profile(
        len(x),
        [
            (0, 0),
            (start, 0),
            (e["close"] - 40, 1),
            (e["close"] + 45, 1),
            (e["start"], 0),
            (e["stop"], 0),
            (e["stop"] + 80, 1),
            (e["release"] + 15, 1),
            (end, 0),
            (len(x) - 1, 0),
        ],
    )
    if deposit:
        wave[: e["stop"]] = 0
    corr = gaussian_filter1d(err, 7, axis=0, mode="nearest")
    delta = np.zeros_like(b[:, ARM])
    delta[65 : 65 + len(src)] = corr
    delta *= wave[:, None] * gain / 100
    lo, hi = np.array([m.joint(n).range for n in BODY[15:22]]).T
    out = b.copy()
    active = wave > 0
    out[active, ARM] = np.clip(b[active, ARM] + delta[active], lo, hi)
    require(
        np.array_equal(out[~active], b[~active])
        and np.array_equal(out[:, :22], b[:, :22])
        and np.array_equal(out[:, 29:], b[:, 29:]),
        "outside left arm",
    )
    return out


def build(out, gain, deposit=False):
    row = read(BASE / "profile.json")
    for f in ("scene.xml", "reference.npz"):
        shutil.copyfile(BASE / f, out / f)
    m = model(out)
    with np.load(BASE / "input.npz") as z:
        b, q, h = z["body"], z["initial"], z["hands"]
    new = plan(m, b, row, gain, deposit)
    description = "Correct only 7 left arm reference angles during pickup and deposit. Gaussian sigma 7 ticks on source minus certified actual joint angles at identical times. Cubic taper [321,395,480,548] and [1012,1092,1310,1390]. No source tokens. Retain previous offline release IK, hands, gait, clock, G and proxy-only gates."
    if deposit:
        description = description.replace("pickup and deposit", "deposit only").replace(
            "[321,395,480,548] and ", ""
        )
    prediction = "Correct excess elbow flexion while preserving lift and controlled deposit."
    c = dict(
        parent=PARENT,
        factor="arm_refine",
        value=gain,
        deposit_only=deposit,
        description=description,
        prediction=prediction,
    )
    row.update(
        treatment=c,
        approach=f"deposit{gain}" if deposit else f"refine{gain}",
        prediction=prediction,
        local_sha=digest(targets(m, new)),
        reference_change=dict(
            max_abs_rad_vs_parent=abs(new[:, 7:] - b[:, 7:]).max(0), hand_max_vs_parent=0.0
        ),
    )
    row["reference"] += f" Previous offline IK retained as input. {description} Gain {gain}%."
    e = row["events"]
    save(out / "static_contact.json", probe(m, new, h, q, e["anchor"], e["release"], e["opening"]))
    return row, q, new, h


def check_pair(folder, record, files, old):
    previous = read(BASE / "profile.json")
    parent = BASE.parents[1]
    require(
        read(parent / "execution_audit.json")["cases"][BASE.name]["selected"] == TRIAL.name
        and old["runtime"] == record["runtime"]
        and old["budget"] == record["budget"]
        and old["control"]["stage_interfaces"][3:] == record["control"]["stage_interfaces"][3:]
        and all(
            old["physics"][k]
            == json.loads(json.dumps(record["physics"][k], default=lambda v: v.tolist()))
            for k in (
                "safety_gates",
                "pd_parameters",
                "action_permissions",
                "acceptance_thresholds",
            )
        ),
        "parent setup drift",
    )
    require(
        len({r["treatment"].get("deposit_only", False) for r in record["cases"]}) == 1,
        "mixed arm windows",
    )
    for row in record["cases"]:
        d = folder / "cases" / row["name"]
        current = read(d / "profile.json")
        require(
            row["proxy"]
            and row["release_review_required"]
            and all(
                v == current[k]
                for k, v in previous.items()
                if k
                not in (
                    "name",
                    "planning_s",
                    "reference",
                    "body_sha",
                    "local_sha",
                    "treatment",
                    "approach",
                    "reference_change",
                    "prediction",
                )
            )
            and all(sha(d / f) == sha(BASE / f) for f in ("scene.xml", "reference.npz")),
            "proxy task drift",
        )
    files.extend(TRIAL / k for k in ("frames.npz", "replay.json", "result.json", "plan.json"))
    files.extend([BASE / "done.json", Path(__file__).parent / "tools/precision.py"])
    record["control"] = old["control"]
    for stage in (2,) if record["cases"][0]["treatment"]["deposit_only"] else (0, 2):
        record["control"]["stage_interfaces"][stage]["target_source"] += (
            " Offline left arm source-error correction as in treatment, after inherited reference."
        )
    record["metrics"] = old["metrics"]
    record["metrics"]["endpoint_error_definition"] += (
        " Arm tracking relative to measured source at source-clock ticks, wrists relative to pelvis. ik_plan describes inherited pre-correction release IK only."
    )
    record["purpose"]["hypothesis"] = record["cases"][0]["prediction"]
    record["purpose"]["planned_changes"].append(
        "Within-batch factor is correction percentage in treatment.value. Measured actual placement is projected independently. Report placement drift; arm and wrist precision are extra diagnostics, no training."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "bag_refine.plan, certified settle45 measurements, no inherited latent. Existing mobile mode0 controller."
    )


def fidelity(m, ref, x):
    src = ref["pose"]
    v = features(m, src, ref["measured"], x[65 : 65 + len(src)])
    scores = aggregate(v)
    return dict(metrics=scores, flags=flags(scores, True))
