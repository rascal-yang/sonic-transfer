"""H01 lift: move the elbows out while retaining the paired wrist position and orientation."""

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from clearance import profile
from sonic_transfer.common import BODY, indices, require, sha, read
from sonic_transfer.source import model
from carton_transfer import prior_case, prior_transfer, transfer


def adjust(m, b, t, cm):
    require(cm in (2, 4, 6), "elbow magnitude")
    k = indices(m, BODY)
    d = mj.MjData(m)
    out = b.copy()
    ramp = profile(len(b), [(0, 0), (t + 25, 0), (t + 80, 0.01 * cm), (len(b) - 1, 0.01 * cm)])
    logs = {}
    for s, sign, j in [("left", -1, 15), ("right", 1, 22)]:
        w = m.body(s + "_wrist_yaw_link").id
        e = m.body(s + "_elbow_link").id
        a = k[j : j + 7]
        lo, hi = m.jnt_range[m.dof_jntid[a - 1]].T
        jp, jr, je = np.zeros((3, 3, m.nv))
        errors = []
        for i in np.flatnonzero(ramp):
            d.qpos[:7] = b[i, :7]
            d.qpos[k] = b[i, 7:]
            init = d.qpos[a].copy()
            mj.mj_kinematics(m, d)
            target = d.xpos[w].copy()
            aim = d.xmat[w].reshape(3, 3).copy()
            orig = d.xpos[e, 1]
            for it in range(14):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                dx = target - d.xpos[w]
                dr = Rotation.from_matrix(aim @ d.xmat[w].reshape(3, 3).T).as_rotvec()
                dy = orig + sign * ramp[i] - d.xpos[e, 1]
                if it == 13:
                    break
                mj.mj_jacBody(m, d, jp, jr, w)
                mj.mj_jacBody(m, d, je, None, e)
                J = np.vstack([jp, 0.15 * jr, 0.4 * je[1]])[:, a - 1]
                err = np.r_[dx, 0.15 * dr, 0.4 * dy]
                dq = np.linalg.solve(
                    J.T @ J + 0.0005 * np.eye(7), J.T @ err - 0.00012 * (d.qpos[a] - init)
                )
                d.qpos[a] = np.clip(
                    d.qpos[a] + np.clip(dq, -0.08, 0.08),
                    np.maximum(lo, init - 0.32),
                    np.minimum(hi, init + 0.32),
                )
            out[i, 7 + j : 14 + j] = d.qpos[a]
            errors.append(
                [
                    np.linalg.norm(dx),
                    np.linalg.norm(dr),
                    abs(dy),
                    max(abs(d.qpos[a] - init)),
                    sign * (d.xpos[e, 1] - orig),
                ]
            )
        logs[s] = dict(
            peak_m_rad_m_rad_m=np.max(errors, axis=0),
            min_tail_shift_m=float(np.min(np.array(errors)[-50:, 4])),
            ramp=[t + 25, t + 80],
        )
    require(
        np.isfinite(out).all()
        and np.array_equal(out[: t + 26], b[: t + 26])
        and np.array_equal(out[:, :22], b[:, :22]),
        "elbow scope",
    )
    return out, logs


def build(out, cm):
    r, q, b, h = transfer(out, 3)
    b, log = adjust(model(out), b, r["offline_ik"]["last_low"], cm)
    r.update(
        elbow_cm=cm,
        elbow_ik=log,
        prediction="Shift elbows out after pickup while keeping matched wrist pose targets. Check measured upper-arm contact in the last second, tilt, support and deformation.",
    )
    r["reference"] += (
        f" Elbows out {cm}cm at ticks 542..597 then held. Both wrist poses targeted from transfer baseline, measured states may differ."
    )
    return r, q, b, h


def match(folder, record, files):
    from carton_transfer import match_transfer

    match_transfer(folder, record, files)
    for k, h in read(prior_transfer / "contract.sha256").items():
        require(sha(prior_transfer / k) == h, "elbow anchor")
    old = read(prior_transfer / "experiment.json")
    profile0 = read(prior_case / "profile.json")
    frozen = read(prior_transfer / "hashes.json")
    files.extend(
        prior_transfer / k
        for k in ("experiment.json", "hashes.json", "contract.sha256", "execution_audit.json")
    )
    for f in [
        prior_transfer / "physics.json",
        *[prior_case / f for f in ("profile.json", "input.npz", "scene.xml", "reference.npz")],
    ]:
        require(sha(f) == frozen[str(f)], "carton elbow input")
        files.append(f)
    require(
        read(prior_transfer / "execution_audit.json")["passed"]
        and old["control"] == record["control"]
        and old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["budget"] == record["budget"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "elbow control drift",
    )
    reaching = any("reach_cm" in r for r in record["cases"])
    for r in record["cases"]:
        p = folder / "cases" / r["name"]
        require(
            (r.get("reach_cm") == 3 if reaching else r.get("elbow_cm") in (2, 4))
            and all(
                profile0[k] == r[k]
                for k in (
                    "raw_sha",
                    "initial_sha",
                    "episode",
                    "ticks",
                    "hand_sha",
                    "carton_yaw",
                    "inward_cm",
                )
            )
            and read(folder / "physics.json")[p.name]
            == read(prior_transfer / "physics.json")[prior_case.name]
            and all(sha(p / f) == sha(prior_case / f) for f in ("scene.xml", "reference.npz")),
            "elbow recipe",
        )
        with np.load(prior_case / "input.npz") as before, np.load(p / "input.npz") as after:
            if reaching:
                expected, _ = reach(model(p), before["body"])
            else:
                expected, logs = adjust(model(p), before["body"], 517, r["elbow_cm"])
                require(
                    all(
                        v["min_tail_shift_m"] > 0.009
                        and v["peak_m_rad_m_rad_m"][0] < 0.011
                        and v["peak_m_rad_m_rad_m"][1] < 0.05
                        for v in logs.values()
                    ),
                    "elbow residual",
                )
            require(
                np.array_equal(expected, after["body"])
                and np.array_equal(before["hands"], after["hands"])
                and np.array_equal(before["initial"], after["initial"]),
                "elbow commands",
            )
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Secondary elbow-out offline IK 542..597 then held. Preserve reference wrist poses as soft targets."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "carton_elbow.py after carton_transfer.py. No prompt."
    )
    record["purpose"].update(
        baseline_paths=[str(prior_transfer)],
        planned_changes=[
            "Same H01 source 3 as 0148. Only secondary elbow-out IK magnitude differs. Wrist pose, fingers, timing, source, physics and quality targets unchanged. Original G sites, fresh measured center. Same post-export support rule also applied at selection to continue searching on rejection."
        ],
    )

    if reaching:
        record["control"]["stage_interfaces"][0]["target_source"] = (
            old["control"]["stage_interfaces"][0]["target_source"]
            + " Additional paired wrist reach IK X -3cm, ticks 542..597 then hold."
        )
        record["purpose"]["planned_changes"] = [
            "Against 0148 source 3 only additional forward reach of both wrists. X -3 cm, orientation target unchanged, no elbow objective. Same timing, hands, controller, pose gates, G offsets and physical gates. Same post-export support check also at selection."
        ]


def reach(m, body):
    from clearance import vertical

    knots = [(0, 0.0), (542, 0.0), (597, 0.03), (len(body) - 1, 0.03)]
    out, log = vertical(
        m, body, dict(left=knots, right=knots), direction=np.array([-1.0, 0.0, 0.0])
    )
    require(
        np.array_equal(out[:543], body[:543])
        and all(
            np.all(v["peak_errors_m_rad_and_delta_rad"] < np.array([0.01, 0.015, 0.25]))
            for v in log.values()
        ),
        "wrist reach",
    )
    return out, log


def forward(out):
    r, q, b, h = transfer(out, 3)
    b, log = reach(model(out), b)
    r.update(
        reach_cm=3,
        reach_plan=log,
        prediction="Move the carton away from upper arm contact by reaching both wrists forward during late lift. Check sustained clearance, terminal support and tilt.",
    )
    r["reference"] += (
        " Secondary world X -3cm paired wrist targets ramp 542..597 then held. Same orientation targets, no elbow shift objective."
    )
    return r, q, b, h
