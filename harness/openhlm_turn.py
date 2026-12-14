"""Retarget the turn after releasing the can, compensating the source step toward the desk."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from clearance import profile
from openhlm_wrist import build as wrist
from sonic_transfer.common import BODY, indices, norm, read, require, ROOT, sha
from sonic_transfer.source import model

base = ROOT / "experiments/2026-12/14/20261214_0301_humano_replay"
old = base / "cases/openhlm_redcan-32-wrist100"


def shift(m, b, cm):
    # Foot contact windows determined from the frozen measured sole trajectories.
    n = len(b)

    def offset(knots):
        return -cm * 0.01 * profile(n, [(0, 0), *knots, (n - 1, 1)])

    pelvis = offset([(1355, 0), (1480, 1)])
    feet = [
        offset([(1355, 0), (1396, 0.42), (1414, 0.42), (1452, 1)]),
        offset([(1380, 0), (1418, 0.64), (1444, 0.64), (1480, 1)]),
    ]
    out = b.copy()
    addr = indices(m, BODY)
    d = mj.MjData(m)
    jp, jr = np.zeros((2, 3, m.nv))
    err = []
    for side in [0, 1]:
        k = addr[6 * side : 6 * side + 6]
        link = m.body(("left", "right")[side] + "_ankle_roll_link").id
        lo, hi = m.jnt_range[m.dof_jntid[k - 1]].T
        for i in np.flatnonzero(feet[side] != pelvis):
            d.qpos[:7] = b[i, :7]
            d.qpos[addr] = b[i, 7:]
            origin = d.qpos[k].copy()
            mj.mj_kinematics(m, d)
            target = d.xpos[link] + np.array([0, feet[side][i] - pelvis[i], 0])
            aim = d.xmat[link].reshape(3, 3).copy()
            for j in range(8):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                dp = target - d.xpos[link]
                dr = Rotation.from_matrix(aim @ d.xmat[link].reshape(3, 3).T).as_rotvec()
                if j == 7:
                    break
                mj.mj_jacBody(m, d, jp, jr, link)
                J = np.vstack([jp, 0.18 * jr])[:, k - 1]
                delta = np.linalg.solve(
                    J.T @ J + 0.001 * np.eye(6),
                    J.T @ np.r_[dp, 0.18 * dr] - 0.0005 * (d.qpos[k] - origin),
                )
                d.qpos[k] = np.clip(
                    d.qpos[k] + np.clip(delta, -0.08, 0.08),
                    np.maximum(lo, origin - 0.30),
                    np.minimum(hi, origin + 0.30),
                )
            out[i, 7 + 6 * side : 13 + 6 * side] = d.qpos[k]
            err.append([norm(dp), norm(dr), max(abs(d.qpos[k] - origin))])
    return out, dict(
        offset_cm=cm,
        peak_error_m_rad_delta_rad=np.max(err, axis=0),
        window=[1355, 1480],
        first_possible_token=1310,
    )


def build(out, cm):
    row, q, b, h = wrist(out, 1.0)
    b, log = shift(model(out), b, cm)
    row.update(
        turn_step=log,
        reference=row["reference"]
        + " Leg IK during post-release turn only, using source step timings; no modification to measured fidelity targets.",
        prediction="Compensating the source lateral return step should prevent a hip strike while preserving the right hand transfer and an upright can.",
    )
    return row, q, b, h


def freeze(folder, record, files):
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "wrist baseline")
    meta = read(base / "experiment.json")
    hashes = read(base / "hashes.json")
    files.extend(
        base / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "physics.json",
        )
    )
    files.extend(old / k for k in ("try00/result.json", "done.json"))
    for k in ("scene.xml", "reference.npz", "input.npz", "profile.json"):
        require(sha(old / k) == hashes[str(old / k)], "parent drift")
        files.append(old / k)
    record["control"]["stage_interfaces"][0].update(
        ik_used=True,
        target_source="source measured joints, offline release IK, measured root feedback",
    )
    require(
        sha(base / "physics.json") == hashes[str(base / "physics.json")]
        and read(base / "execution_audit.json")["passed"]
        and meta["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and all(meta[k] == record[k] for k in ("control", "budget"))
        and meta["runtime"]["model_hashes"] == record["runtime"]["model_hashes"],
        "wrist baseline pairing",
    )
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        require(
            sha(c / "scene.xml") == sha(old / "scene.xml")
            and sha(c / "reference.npz") == sha(old / "reference.npz")
            and read(folder / "physics.json")[c.name] == read(base / "physics.json")[old.name],
            "same geometry",
        )
        with np.load(old / "input.npz") as x, np.load(c / "input.npz") as y:
            b = x["body"]
            planned, _ = shift(model(c), b, r["turn_step"]["offset_cm"])
            require(
                np.array_equal(x["initial"], y["initial"])
                and np.array_equal(x["hands"], y["hands"])
                and np.array_equal(planned, y["body"])
                and np.array_equal(b[:1355], planned[:1355])
                and np.array_equal(b[:, 19:], planned[:, 19:])
                and np.array_equal(b[1481:], planned[1481:]),
                "leg only",
            )
    record["control"]["stage_interfaces"][0]["target_source"] += " and offline turn step IK"
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only lateral landing offset of the return turn via offline per-leg IK at ticks 1355..1480. Encoder uses 45.5 ticks of lookahead, so no change expected before tick 1310. Preserve wrist IK, hands, posture fidelity targets, scene and acceptance. XY place again if needed."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "openhlm_turn.shift and runner.proposals"
    )
