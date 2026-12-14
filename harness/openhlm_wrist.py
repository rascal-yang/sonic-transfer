"""Single rigid correction around the held object's centre, right wrist only."""

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from clearance import profile
from openhlm import build as registered, TOP, HALF, HEIGHT
from sonic_transfer.common import ROOT, BODY, indices, require, sha, read, norm
from sonic_transfer.source import model

base = ROOT / "experiments/2026-12/14/20261214_0259_humano_replay"
old = base / "cases/openhlm_redcan-32-register"


def correction(m, b, h, row, gain, *, xy_gain=1.0):
    p = read(old / "try00/result.json")
    tick = 65 + row["release"]
    datum = next(t for t in p["can_diagnostics"] if t["tick"] == tick)
    require(
        abs(p["redcan"]["last"] - tick) <= 10 and p["redcan"]["held"] > 50, "no holding evidence"
    )
    axis = datum["axis"]
    pivot = np.array(datum["can"])
    # Minimal rotation from the measured can axis to vertical.
    omega = Rotation.align_vectors(np.array([[0.0, 0.0, 1.0]]), np.array([axis]))[0].as_rotvec()
    delta = np.r_[row["pad_xy"], TOP + HALF + HEIGHT + 0.007] - pivot
    delta[:2] *= xy_gain
    end = len(b) - 1
    start = 65 + row["closure"] + 100
    u = profile(
        len(b),
        [(0, 0), (start, 0), (tick - 130, gain), (tick + 35, gain), (tick + 125, 0), (end, 0)],
    )
    out = b.copy()
    joints = indices(m, BODY)
    arm = joints[-7:]
    low, high = m.jnt_range[m.dof_jntid[arm - 1]].T
    wrist = m.body("right_wrist_yaw_link").id
    d = mj.MjData(m)
    jp, jr = np.zeros((2, 3, m.nv))
    err = []
    for i in np.flatnonzero(u):
        d.qpos[:7] = b[i, :7]
        d.qpos[joints] = b[i, 7:]
        init = d.qpos[arm].copy()
        mj.mj_kinematics(m, d)
        twist = Rotation.from_rotvec(u[i] * omega).as_matrix()
        # Rotate about estimated local vector from wrist to can centre.
        hand_to_can = np.array([-0.10, 0.05, -0.04])
        aim = twist @ d.xmat[wrist].reshape(3, 3)
        target = d.xpos[wrist] + u[i] * delta + hand_to_can - twist @ hand_to_can
        for j in range(12):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            dp = target - d.xpos[wrist]
            dr = Rotation.from_matrix(aim @ d.xmat[wrist].reshape(3, 3).T).as_rotvec()
            if j == 11:
                break
            mj.mj_jacBody(m, d, jp, jr, wrist)
            J = np.vstack([jp, jr * 0.13])[:, arm - 1]
            dq = np.linalg.solve(
                J.T @ J + np.eye(7) * 0.0015,
                J.T @ np.r_[dp, 0.13 * dr] - 0.00055 * (d.qpos[arm] - init),
            )
            d.qpos[arm] = np.clip(
                d.qpos[arm] + np.clip(dq, -0.12, 0.12),
                np.maximum(low, init - 0.50),
                np.minimum(high, init + 0.50),
            )
        out[i, -7:] = d.qpos[arm]
        err.append([norm(dp), norm(dr), norm(out[i, -7:] - init)])
    return out, dict(
        origin=datum,
        delta=delta,
        rotation=omega,
        window=[start, tick + 125],
        scale=gain,
        peak_error_m_rad_jointnorm=np.max(err, axis=0),
    )


def build(out, gain, *, xy_gain=1.0):
    row, q, b, h = registered(out, 32, True)
    b, log = correction(model(out), b, h, row, gain, xy_gain=xy_gain)
    row.update(
        wrist_transfer=log,
        reference=row["reference"]
        + " Offline IK on only the right arm for a held-can correction at release. Compare against original measured poses.",
        prediction="Reducing release tilt and lateral offset should increase stable placement on pad, without changing the finger profile. Turning collisions still count.",
    )
    return row, q, b, h


def freeze(folder, record, files):
    from campaign import interface

    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "registered baseline")
    p = read(base / "experiment.json")
    hashes = read(base / "hashes.json")
    files.extend(
        base / k
        for k in (
            "experiment.json",
            "hashes.json",
            "physics.json",
            "contract.sha256",
            "execution_audit.json",
        )
    )
    files.extend(old / k for k in ("try00/result.json", "done.json"))
    for k in ["scene.xml", "profile.json", "reference.npz", "input.npz"]:
        require(sha(old / k) == hashes[str(old / k)], "parent drift")
        files.append(old / k)
    require(
        sha(base / "physics.json") == hashes[str(base / "physics.json")]
        and read(base / "execution_audit.json")["passed"]
        and p["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and all(p[k] == record[k] for k in ("control", "budget"))
        and p["runtime"]["model_hashes"] == record["runtime"]["model_hashes"],
        "baseline pairing",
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
            b, h = x["body"], x["hands"]
            planned, _ = correction(model(c), b, h, r, r["wrist_transfer"]["scale"])
            require(
                np.array_equal(x["initial"], y["initial"])
                and np.array_equal(h, y["hands"])
                and np.array_equal(planned, y["body"])
                and np.array_equal(b[:, :-7], planned[:, :-7]),
                "right arm only",
            )
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only scalar gain on an SE(3) release correction on measured held can. Right wrist IK in source reference before SONIC mode0. No finger, reset, physics, quality or other joint reference changes. Reproject XY after new commands."
        ],
    )
    record["control"]["stage_interfaces"][0] = interface(
        "retarget",
        "mode0",
        "source measured joints, offline release IK, measured root feedback",
        True,
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "openhlm_wrist.correction and runner.proposals"
    )
