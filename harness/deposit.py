"""Retarget the right arm to delay early support contact. Fixed source and release clock."""

from pathlib import Path
import numpy as np
from clearance import vertical
from mobile import scheduled, targets
from openhlm_return import build as baseline
from sonic_transfer.common import ROOT, sha, read, digest, require
from sonic_transfer.source import model
from tools.contact_quality import measure, issues, LIMITS

BASE = ROOT / "experiments/2026-12/14/20261214_0607_humano_replay"
CASE = BASE / "cases/openhlm_redcan-32-edge30"
PROOF = CASE / "try00"
HERE = Path(__file__).resolve().parent


def check_motion(m, row, x):
    metrics = measure(m, row, x)
    return dict(contact=metrics, flags=issues(row["task"], metrics))


def template():
    proof = read(PROOF / "replay.json")
    require(
        proof["certified"] and proof["exact"] and all(proof["matched"].values()), "edge30 proof"
    )
    with np.load(PROOF / "frames.npz") as z:
        x = z["qpos"]
    require(digest(x) == proof["trace_sha"], "prior trace")
    return check_motion(model(CASE), read(CASE / "profile.json"), x)


def arc(n, first, release, mm):
    # Ramp to the requested height at the observed first contact. Start lowering
    # after one third of the interval and restore the original final approach.
    span = release - first
    require(60 <= span and first > span // 2 and release < n and 0 < mm <= 30, "deposit interval")
    h = mm / 1000
    return [
        (0, 0),
        (first - 2 * span // 5, 0),
        (first, h),
        (first + span // 3, h),
        (release - span // 5, 0),
        (n - 1, 0),
    ]


def adjust(m, body, row, control):
    contact = control["contact"]
    release = row["release"] + 65
    require(
        contact["late"]["release"] == release
        and contact["lift"] < contact["deposit"]["first"]
        and row["side"] == 1,
        "held right before landing",
    )
    knots = arc(len(body), contact["deposit"]["first"], release, row["deposit_mm"])
    require(knots[1][0] > contact["lift"] and knots[-2][0] < row["mobile"]["start"], "carry only")
    return vertical(
        m,
        body,
        dict(left=[(0, 0), (len(body) - 1, 0)], right=knots),
        direction=np.array([0.0, 0.0, 1.0]),
    )


def build(out, mm):
    row, q, b, h = baseline(out, 30)
    m = model(out)
    row.update(deposit_mm=mm)
    b, log = adjust(m, b, row, template())
    row.update(
        deposit_plan=log,
        local_sha=digest(targets(m, b)),
        reference=row["reference"]
        + " Elevate right wrist during approach to the pad. Use prior measured contact and source release as timing anchors.",
        prediction="Delay premature pad contact to reduce tangential travel while preserving timing, release and collision-free return.",
    )
    return row, q, b, h


def freeze(folder, record, files):
    from tools.precision import LIMITS as arm_limits

    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "edge30 contract")
    prior = read(CASE / "profile.json")
    parent = read(BASE / "experiment.json")
    audit = read(BASE / "execution_audit.json")
    require(
        audit["passed"] and audit["cases"][CASE.name]["selected"] == "try00", "baseline admission"
    )
    frozen = read(BASE / "hashes.json")
    files.extend(
        BASE / k
        for k in ("experiment.json", "contract.sha256", "hashes.json", "execution_audit.json")
    )
    files.extend(PROOF / k for k in ("replay.json", "frames.npz"))
    for p in [
        BASE / "physics.json",
        *(CASE / k for k in ("input.npz", "reference.npz", "profile.json", "scene.xml")),
        *(
            HERE / k
            for k in (
                "mobile.py",
                "openhlm.py",
                "openhlm_return.py",
                "openhlm_retreat.py",
                "openhlm_wrist.py",
                "openhlm_pad.py",
                "clearance.py",
                "dynamics.py",
                "gates.py",
                "tools/dataset.py",
                "tools/precision.py",
                "tools/training.py",
            )
        ),
        *(Path(k) for k in frozen if "0259_humano_replay/cases/openhlm_redcan-32-register" in k),
    ]:
        require(sha(p) == frozen[str(p)], "edge30 input drift " + str(p))
        files.append(p)
    stage = record["control"]["stage_interfaces"][0]
    stage.update(
        {
            k: parent["control"]["stage_interfaces"][0][k]
            for k in ("ik_used", "target_source", "lower_body_interface")
        }
    )
    require(
        record["control"] == parent["control"]
        and parent["runtime"] == record["runtime"]
        and all(
            parent["physics"][k] == record["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "edge30 controls",
    )
    prior_motion = template()
    require(prior_motion["flags"] == ["deposit.tangent_m"], "baseline contact evidence")
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        spec = read(c / "profile.json")
        changed = {"local_sha", "name", "body_sha", "planning_s", "reference", "prediction"}
        require(
            all(spec[k] == v for k, v in prior.items() if k not in changed)
            and spec["proxy"]
            and all(sha(c / k) == sha(CASE / k) for k in ("scene.xml", "reference.npz"))
            and read(folder / "physics.json")[c.name] == read(BASE / "physics.json")[CASE.name],
            "edge30 pairing",
        )
        m = model(c)
        with np.load(CASE / "input.npz") as x, np.load(c / "input.npz") as y:
            b, log = adjust(m, x["body"], r, prior_motion)
            start, end = log["right"]["knots"][1][0], log["right"]["knots"][-2][0]
            require(
                all(np.array_equal(x[k], y[k]) for k in ("initial", "hands"))
                and np.array_equal(y["body"], b)
                and not np.array_equal(x["body"], b)
                and np.array_equal(b[:, :-7], x["body"][:, :-7])
                and np.array_equal(b[: start + 1], x["body"][: start + 1])
                and np.array_equal(b[end:], x["body"][end:])
                and digest(targets(m, b)) == r["local_sha"],
                "deposit right arm only",
            )
        record["budget"]["feedback_calls"] = (
            str(len(scheduled(r["mobile"], r["ticks"])))
            + " PLAN calls per complete direct episode, none in XY placement or certification."
        )
        require(record["budget"] == parent["budget"], "budget")
    record["metrics"]["pad_review"] = parent["metrics"]["pad_review"]
    require(record["metrics"]["pad_review"]["limits"] == arm_limits, "arm screen")
    record["metrics"]["support_audit"] = dict(
        baseline=prior_motion,
        limits=LIMITS,
        definition="tools.contact_quality.measure. Median contact material point tangential motion between consecutive 50 Hz contacts summed within stage. No bridging gaps. Same offline contact gate on baseline and candidates. Enforce on physical successes before certification and during isolated export replay.",
    )
    record["purpose"].update(
        baseline_paths=[str(CASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only height amplitude of an approach arc on right wrist from prior pad contact to original final approach. Source, reset, timing, withdrawal, planner, hand targets, physical gates, G budget, bilateral motion limits identical. Original direct position is paired. Additional contact review veto can continue search on native successes. Proxy only. No source tokens, online SONIC preview may affect earlier commands."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "deposit.arc and clearance.vertical, mobile.Mobile, runner.proposals"
    )
