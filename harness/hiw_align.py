"""Use certified bottle positions to shape an offline wrist reference near release."""

from pathlib import Path
import json, shutil
import numpy as np
from mobile import scheduled, targets
from clearance import vertical
from sonic_transfer.common import ROOT, read, require, sha, digest, norm
from sonic_transfer.source import model

BASE = ROOT / "experiments/2026-12/14/20261214_0640_humano_replay"
CASE = BASE / "cases/hiw_8-11-b22-late8-g78"
TRIAL = CASE / "try02"


def aligned(m, row, b, mm):
    proof = read(TRIAL / "replay.json")
    with np.load(TRIAL / "frames.npz") as z:
        x = z["qpos"]
    require(
        proof["certified"]
        and proof["exact"]
        and all(proof["matched"].values())
        and proof["integration_sha"] == read(TRIAL / "result.json")["integration_sha"]
        and digest(x) == proof["trace_sha"]
        and len(x) == len(b),
        "parent evidence",
    )
    k = 65 + row["release"]
    j = m.joint("payload_free").qposadr[0]
    delta = row["bin_xy"] - x[k - 19 : k + 1, j : j + 2]
    center = delta.mean(axis=0)
    vec = center / np.linalg.norm(center)
    dist = norm(delta)
    require(
        k == 718
        and mm in (5, 10, 15, 20, 25, 30)
        and np.all(delta @ vec > 0)
        and np.all(x[k - 19 : k + 1, j + 2] > row["bin_height"])
        and dist.max() > row["bin_radius"],
        "release evidence",
    )
    n = len(b) - 1
    z = mm / 1000
    knots = dict(
        left=[(0, 0), (k - 80, 0), (k - 27, z), (k + 12, z), (k + 58, 0), (n, 0)],
        right=[(0, 0), (n, 0)],
    )
    out, diag = vertical(m, b, knots, direction=np.r_[vec, 0.0])
    require(
        np.array_equal(out[: k - 79], b[: k - 79])
        and np.array_equal(out[k + 58 :], b[k + 58 :])
        and np.array_equal(out[:, 29:], b[:, 29:])
        and np.array_equal(out[:, :22], b[:, :22]),
        "left arm only",
    )
    return out, dict(
        mm=mm,
        source_release=k,
        reference_direction=vec,
        baseline_margin_m=row["bin_radius"] - dist.max(),
        ideal_margin_m=row["bin_radius"] - norm(delta - vec * z).max(),
        offline=diag,
    )


HIP_ROOT = ROOT / "experiments/2026-12/14/20261214_0814_humano_replay_02"
HIP_CASE = HIP_ROOT / "cases/hiw_8-11-align20"
HIP_TRIAL = HIP_CASE / "try02"


def clear_hip(m, row, b, mm):
    import mujoco as mj
    from sonic_transfer.common import rot

    with np.load(HIP_TRIAL / "frames.npz") as z:
        x = z["qpos"]
    proof = read(HIP_TRIAL / "replay.json")
    require(
        mm in (3, 6, 9, 12, 15, 18, 21, 24, 27, 30)
        and proof["certified"]
        and proof["exact"]
        and all(proof["matched"].values())
        and digest(x) == proof["trace_sha"]
        and proof["integration_sha"] == read(HIP_TRIAL / "result.json")["integration_sha"]
        and len(x) == len(b),
        "hip parent",
    )
    d = mj.MjData(m)
    samples = []
    for i in range(65 + row["closure"], 65 + row["release"]):
        d.qpos[:] = x[i]
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            if c.dist >= 0:
                continue
            a, v = (m.body(j).name for j in m.geom_bodyid[c.geom])
            if {a, v} == {"left_hip_roll_link", "payload"}:
                n = c.frame[:3] * (1 if v == "payload" else -1)
                ref = (rot(b[i, 3:7]) * rot(x[i, 3:7]).inv()).apply(n)
                samples.append((i, float(-c.dist), ref))
    require(samples, "no measured hip contact")
    direction = np.average([x[2] for x in samples], axis=0, weights=[x[1] for x in samples])
    direction /= np.linalg.norm(direction)
    lo = samples[0][0] - 47
    hi = samples[-1][0] + 47
    require(
        lo > row["mobile"]["start"] and hi < 638 and min(d[2] @ direction for d in samples) > 0.85,
        "ambiguous normals",
    )
    n = len(x) - 1
    knots = dict(
        left=[(0, 0), (lo, 0), (lo + 39, mm / 1000), (hi - 39, mm / 1000), (hi, 0), (n, 0)],
        right=[(0, 0), (n, 0)],
    )
    out, diag = vertical(m, b, knots, direction=direction)
    require(
        np.array_equal(out[: lo + 1], b[: lo + 1])
        and np.array_equal(out[hi:], b[hi:])
        and np.array_equal(out[:, 29:], b[:, 29:])
        and np.array_equal(out[:, :22], b[:, :22]),
        "carry only",
    )
    return out, dict(mm=mm, direction=direction, samples=samples, lo=lo, hi=hi, offline=diag)


def hip(out, mm):
    row = read(HIP_CASE / "profile.json")
    for k in ("scene.xml", "reference.npz"):
        shutil.copyfile(HIP_CASE / k, out / k)
    m = model(out)
    with np.load(HIP_CASE / "input.npz") as z:
        b, info = clear_hip(m, row, z["body"], mm)
        row.update(
            hip_clear=info,
            local_sha=digest(targets(m, b)),
            prediction="Moving along the measured separation normal may keep the carried bottle off the hip without losing opposition or the aligned release.",
        )
        row["reference"] += (
            f" Offline left wrist reference shifted {mm} mm along measured hip contact normals in the carry window."
        )
        return row, z["initial"], b, z["hands"]


def build(out, mm):
    row = read(CASE / "profile.json")
    for k in ("scene.xml", "reference.npz"):
        shutil.copyfile(CASE / k, out / k)
    m = model(out)
    with np.load(CASE / "input.npz") as z:
        b, info = aligned(m, row, z["body"], mm)
        row.update(
            bin_align=info,
            local_sha=digest(targets(m, b)),
            prediction="A short inward displacement may bring the held bottle over the rim throughout the final 20 source-clock ticks before opening.",
        )
        row["reference"] += (
            f" Offline left wrist reference shifted {mm} mm toward the bin during release. Same delayed opening."
        )
        return row, z["initial"], b, z["hands"]


def freeze(folder, record, files):
    clearing = "hip_clear" in record["cases"][0]
    require(all(("hip_clear" in v) == clearing for v in record["cases"]), "mixed interventions")
    base, case, trial, adjust, field = (
        (HIP_ROOT, HIP_CASE, HIP_TRIAL, clear_hip, "hip_clear")
        if clearing
        else (BASE, CASE, TRIAL, aligned, "bin_align")
    )
    prev = read(base / "experiment.json")
    pins = read(base / "hashes.json")
    old = read(case / "profile.json")
    audit = read(base / "execution_audit.json")
    require(
        audit["passed"]
        and audit["cases"][case.name] == read(case / "done.json")
        and audit["cases"][case.name]["selected"] == trial.name
        and all(sha(base / k) == h for k, h in read(base / "contract.sha256").items()),
        "parent contract",
    )
    files.extend(
        base / f
        for f in (
            "hashes.json",
            "contract.sha256",
            "experiment.json",
            "runtime.json",
            "execution_audit.json",
        )
    )
    files.extend(trial / f for f in ("result.json", "frames.npz", "plan.json", "replay.json"))
    files.append(case / "done.json")
    for f in [
        base / "physics.json",
        *(case / k for k in ("profile.json", "input.npz", "scene.xml", "reference.npz")),
        *(
            Path(__file__).parent / k
            for k in (
                "mobile.py",
                "clearance.py",
                "dynamics.py",
                "gates.py",
                "tools/precision.py",
                "tools/contact_quality.py",
            )
        ),
    ]:
        require(sha(f) == pins[str(f)], "parent drift " + str(f))
        files.append(f)
    record["control"]["stage_interfaces"][0]["stage"] = "ticks 0..269 incl offline wrist IK"
    record["control"]["stage_interfaces"].insert(1, prev["control"]["stage_interfaces"][1])
    record["budget"]["feedback_calls"] = (
        str(len(scheduled(old["mobile"], old["ticks"])))
        + " PLAN calls per complete direct run, none during G or independent replay"
    )
    require(
        record["control"] == prev["control"]
        and prev["budget"] == record["budget"]
        and prev["runtime"] == record["runtime"]
        and all(
            record["physics"][k] == prev["physics"][k]
            for k in (
                "acceptance_thresholds",
                "pd_parameters",
                "safety_gates",
                "action_permissions",
            )
        ),
        "runtime and control",
    )
    for row in record["cases"]:
        c = folder / "cases" / row["name"]
        actual = read(c / "profile.json")
        require(
            row["proxy"]
            and all(
                actual[k] == v
                for k, v in old.items()
                if k
                not in ("name", "reference", "body_sha", "local_sha", "prediction", "planning_s")
            )
            and all(sha(c / k) == sha(case / k) for k in ("scene.xml", "reference.npz"))
            and read(folder / "physics.json")[c.name] == read(base / "physics.json")[case.name],
            "scene mismatch",
        )
        with np.load(case / "input.npz") as a, np.load(c / "input.npz") as b:
            expected, diag = adjust(model(c), old, a["body"], row[field]["mm"])
            require(
                np.array_equal(b["body"], expected)
                and all(np.array_equal(a[k], b[k]) for k in ("hands", "initial"))
                and json.loads(json.dumps(diag, default=lambda v: v.tolist())) == actual[field],
                "plan mismatch",
            )
    if clearing:
        record["metrics"] = prev["metrics"]
        record["metrics"]["hip_clear"] = (
            "Hip/payload penetration and left hand opposition in exported geometry at 50 Hz. DLS residuals in hip_clear. Physical gates unchanged."
        )
        record["pipeline"]["ordered_steps"][1] = prev["pipeline"]["ordered_steps"][1]
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "hiw_align.clear_hip, clearance.vertical, mobile.Mobile. No source tokens."
        )
        record["control"]["stage_interfaces"][1]["upper_body_interface"] += (
            " Also offline left wrist DLS during carry only."
        )
        record["purpose"].update(
            baseline_paths=[str(base)],
            hypothesis=record["cases"][0]["prediction"],
            planned_changes=[
                "Only offline carry left wrist displacement (hip_clear.mm). Use depth-weighted hip contact normal in reference pelvis orientation, cubic ticks 490,529,575,614. Retain release alignment and opening, scene, mode0, V2, timing, G and all gates. No latent inheritance. Proxy only."
            ],
        )
        return
    record["control"]["stage_interfaces"][1].update(
        ik_used=True,
        upper_body_interface="Same mode0 upper references with offline left wrist DLS toward bin. Same delayed left Dex3 edge at 726, source midpoint 718.",
    )
    record["metrics"] = prev["metrics"]
    record["metrics"]["bin_alignment"] = (
        "Horizontal payload centre to bin centre in world, final 20 pre-control samples ending at measured Dex1 release midpoint inclusive, require opposed digits for diagnostic. Actual certification unchanged. IK residuals in bin_align."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "hiw_align.aligned, clearance.vertical and mobile.Mobile. Certified states only, no latent reused."
    )
    record["pipeline"]["ordered_steps"][1] = prev["pipeline"]["ordered_steps"][1]
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only offline left arm reference. DLS target shifts toward bin along average observed radial error of try02 during ticks 699..718. Smooth displacement [638,691,730,776] at bin_align.mm. No change to body outside left arm, opening, V2, gates, physical reset or G. Recompute from initial state, no inherited token. Proxy review only."
        ],
    )
