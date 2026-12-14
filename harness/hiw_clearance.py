"""Vary V2 sidestep goal only after selecting a fixed non-grasping arm reference."""

from pathlib import Path
from mobile import scheduled
from hiw_pitch import build as arm, ROOT, RAW
from sonic_transfer.common import read, sha, require

BASE = ROOT / "experiments/2026-12/14/20261214_0629_humano_replay"
CASE = BASE / "cases/hiw_8-11-arm40-g78"


def build(out, cm):
    r, q, b, h = arm(out, 40, "arm")
    r["mobile"]["detour"] = cm / 100
    r.update(
        side_clearance_cm=cm,
        prediction="Increase lateral clearance during turning and retreat to avoid right wrist-table contact while preserving grasp, placement, gait tracking and the inactive arm's fidelity.",
    )
    return r, q, b, h


GAP = ROOT / "experiments/2026-12/14/20261214_0631_humano_replay"


def crouch(out, amplitude):
    require(19 <= amplitude <= 30, "bend amplitude")
    r, q, b, h = build(out, 6)
    r["mobile"]["bend"] = amplitude / 100
    r.update(
        bend_crad=amplitude,
        prediction="A larger V2 symmetric leg flexion reference can reduce hip and knee errors during carry while preserving bin placement, arm, contact, and motion gates.",
    )
    return r, q, b, h


def phases(diff, row):
    import numpy as np
    from sonic_transfer.common import BODY
    from gates import DEFORMATION

    start = row["mobile"]["start"]
    cuts = [
        65,
        row["closure"] + 65,
        start,
        start + 100,
        495,
        615,
        row["release"] + 65,
        row["release"] + 130,
        65 + len(diff),
    ]
    require(np.all(np.diff(cuts) > 0) and diff.shape[1] == len(BODY), "phase coverage")
    out = []
    for left, right in zip(cuts, cuts[1:]):
        segment = diff[left - 65 : right - 65]
        err = np.mean(segment**2, axis=1) ** 0.5
        high = err > DEFORMATION["joints_rad"]
        window = segment[high] if high.any() else segment
        avg = np.mean(window**2, axis=0)
        out.append(
            dict(
                start=left,
                stop=right,
                p95=float(np.percentile(err, 95)),
                ticks_over=int(high.sum()),
                peak_tick=left + int(err.argmax()),
                main_scope="over" if high.any() else "all",
                main=[
                    dict(name=BODY[j], rms=float(avg[j] ** 0.5), bias=float(window[:, j].mean()))
                    for j in np.argsort(-avg)[:5]
                ],
            )
        )
    return out


def freeze(folder, record, files):
    from tools.precision import LIMITS
    from tools.contact_quality import LIMITS as contact

    varying_bend = "bend_crad" in record["cases"][0]
    require(all(("bend_crad" in row) == varying_bend for row in record["cases"]), "single factor")
    base = GAP if varying_bend else BASE
    case = base / "cases/hiw_8-11-gap06-g78" if varying_bend else CASE
    result = case / ("try06/result.json" if varying_bend else "try01/result.json")
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "arm40 contract")
    parent = read(base / "experiment.json")
    hashes = read(base / "hashes.json")
    old = read(case / "profile.json")
    audit = read(base / "execution_audit.json")
    control = read(result)
    require(
        audit["passed"]
        and control["physical"]
        and (
            control["flags"] == ["joints_rad"]
            if varying_bend
            else "external_peak" in control["flags"]
        )
        and "joints_rad" in control["flags"]
        and not control["pad_fidelity"]["violations"],
        "control",
    )
    files.extend(
        base / k
        for k in ("contract.sha256", "experiment.json", "hashes.json", "execution_audit.json")
    )
    files.append(result)
    for f in [
        base / "physics.json",
        RAW / "input.npz",
        *(case / k for k in ("profile.json", "scene.xml", "input.npz", "reference.npz")),
        *(
            Path(__file__).parent / k
            for k in (
                "hiw_intake.py",
                "hiw_pitch.py",
                "mobile.py",
                "dynamics.py",
                "gates.py",
                "tools/contact_quality.py",
                "tools/precision.py",
                "tools/training.py",
                "tools/dataset.py",
                "openhlm_pad.py",
                "deposit.py",
            )
        ),
    ]:
        require(sha(f) == hashes[str(f)], "drift " + str(f))
        files.append(f)
    record["control"]["stage_interfaces"][0]["stage"] = "ticks 0..269 incl offline wrist IK"
    record["control"]["stage_interfaces"].insert(1, parent["control"]["stage_interfaces"][1])
    require(
        record["control"] == parent["control"]
        and record["runtime"] == parent["runtime"]
        and all(
            record["physics"][k] == parent["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "controller",
    )
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        spec = read(c / "profile.json")
        require(
            all(sha(c / k) == sha(case / k) for k in ("input.npz", "reference.npz", "scene.xml"))
            and read(folder / "physics.json")[c.name] == read(base / "physics.json")[case.name],
            "scene, hands and reference",
        )
        require(
            all(
                spec[k] == v
                for k, v in old.items()
                if k not in {"name", "mobile", "prediction", "planning_s"}
            )
            and spec["mobile"] == r["mobile"]
            and (
                r["mobile"] == dict(old["mobile"], bend=r["bend_crad"] / 100)
                and old["mobile"]["bend"] == 0.18
                and old["mobile"]["detour"] == 0.06
                if varying_bend
                else r["mobile"] == dict(old["mobile"], detour=r["side_clearance_cm"] / 100)
                and old["mobile"]["detour"] == 0.05
            ),
            "route only",
        )
        record["budget"]["feedback_calls"] = (
            str(len(scheduled(r["mobile"], r["ticks"])))
            + " PLAN calls per complete direct run, none during G or independent replay"
        )
        require(parent["budget"] == record["budget"], "budget")
    record["metrics"].update(
        endpoint_error_definition=parent["metrics"]["endpoint_error_definition"],
        arm_and_support=parent["metrics"]["arm_and_support"],
    )
    require(
        record["metrics"]["arm_and_support"]["limits"] == LIMITS
        and record["metrics"]["arm_and_support"]["contact"] == contact,
        "limits",
    )
    record["pipeline"]["ordered_steps"][1] = parent["pipeline"]["ordered_steps"][1]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "hiw_clearance.build, mobile.Mobile, runner.proposals"
    )
    record["purpose"].update(
        baseline_paths=[str(case)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only V2 route X detour amplitude. Same envelope, velocity gain, clocks, arm and body inputs, physical and contact gates, G, hands and seeds. Compare direct original reset first. Measured G projection and identical tape for retries per case. No source token. Review only."
        ],
    )

    if varying_bend:
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "hiw_clearance.crouch, mobile.Mobile, runner.proposals"
        )
        record["purpose"]["planned_changes"] = [
            "Only mobile.bend in rad. Existing cubic ramp 270..295 for [-.75,0,0,1,-.25,0] per leg. Fixed route, arm, source, hands, seed, bin, original reset, G, physics, quality and acceptance. Compare original resets. G placements reprojected per tape. Extra phase diagnostics only. No source tokens. Review only."
        ]
        record["metrics"]["phase_tracking"] = (
            "Half-open tick windows at reference edges, close, V2 start, +100, detour ramp, release and +65. Rank per-joint RMS on frames above unchanged joint gate, otherwise on full window."
        )
