"""Add smooth vertical wrist offsets to a reference. No simulator steps or token access."""

import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
from sonic_transfer.common import indices, BODY, require


def profile(n, knots):
    t, z = map(np.array, zip(*knots))
    require(t[0] == 0 and t[-1] == n - 1 and np.all(np.diff(t) > 0), "knot order")
    a = np.interp(np.arange(n), t, np.arange(len(t)))
    i = np.minimum(a.astype(int), len(t) - 2)
    u = a - i
    return z[i] + (z[i + 1] - z[i]) * (3 - 2 * u) * u * u


def vertical(m, body, knots, *, direction=None):
    k = indices(m, BODY)
    d = mj.MjData(m)
    out = body.copy()
    log = {}
    for side, name in enumerate(("left", "right")):
        offset = profile(len(body), knots[name])
        if direction is not None and not np.any(offset):
            continue
        jid = 15 + 7 * side
        addr = k[jid : jid + 7]
        wrist = m.body(name + "_wrist_yaw_link").id
        jids = m.dof_jntid[addr - 1]
        low, high = m.jnt_range[jids].T
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        error = []
        for i in np.flatnonzero(offset):
            d.qpos[:7] = body[i, :7]
            d.qpos[k] = body[i, 7:]
            init = d.qpos[addr].copy()
            mj.mj_kinematics(m, d)
            shift = [0, 0, offset[i]] if direction is None else direction * offset[i]
            target = d.xpos[wrist] + shift
            aim = d.xmat[wrist].reshape(3, 3).copy()
            for j in range(8):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                err = target - d.xpos[wrist]
                dr = Rotation.from_matrix(aim @ d.xmat[wrist].reshape(3, 3).T).as_rotvec()
                if j == 7:
                    break
                mj.mj_jacBody(m, d, jacp, jacr, wrist)
                J = np.vstack([jacp, jacr * 0.12])[:, addr - 1]
                dx = np.r_[err, 0.12 * dr]
                dq = np.linalg.solve(
                    J.T @ J + 0.003 * np.eye(7), J.T @ dx - 0.001 * (d.qpos[addr] - init)
                )
                d.qpos[addr] = np.clip(
                    d.qpos[addr] + np.clip(dq, -0.12, 0.12),
                    np.maximum(low, init - 0.35),
                    np.minimum(high, init + 0.35),
                )
            out[i, jid + 7 : jid + 14] = d.qpos[addr]
            error.append(
                [np.linalg.norm(err), np.linalg.norm(dr), np.max(abs(d.qpos[addr] - init))]
            )
        log[name] = dict(
            knots=knots[name],
            peak_errors_m_rad_and_delta_rad=np.max(error, axis=0),
            frames=len(error),
        )
    require(np.isfinite(out).all() and np.array_equal(body[:, :22], out[:, :22]), "reference")
    return out, log


def hiw_knots(n, k, end):
    return dict(
        left=[
            (0, 0),
            (40, 0),
            (68, 0.059),
            (k - 55, 0.055),
            (k - 7, -0.035),
            (k + 24, -0.035),
            (k + 62, 0.072),
            (k + 157, 0.072),
            (k + 215, 0.025),
            (end - 90, 0.025),
            (end - 20, 0),
            (n - 1, 0),
        ],
        right=[
            (0, 0),
            (45, 0),
            (70, 0.060),
            (k + 130, 0.06),
            (k + 205, 0.105),
            (end - 118, 0.105),
            (end - 60, 0),
            (n - 1, 0),
        ],
    )


def swing(m, body, start, end, gain):
    """Scale periodic 12-leg-joint component only. Keep cadence and path targets."""
    from scipy.ndimage import gaussian_filter1d

    n = len(body)
    env = profile(n, [(0, 0), (start, 0), (start + 30, 1), (end - 30, 1), (end, 0), (n - 1, 0)])
    q = body[:, 7:19]
    residual = q - gaussian_filter1d(q, 14, axis=0, mode="nearest")
    lo, hi = np.array([m.joint(k).range for k in BODY[:12]]).T
    require(np.all((q >= lo) & (q <= hi)), "source outside leg bounds")
    b = body.copy()
    b[:, 7:19] = np.clip(q + (gain - 1) * env[:, None] * residual, lo, hi)
    return b


def withdraw(body, scale):
    """Raise the idle forearm and fold it back before lowering beside the hip."""
    b = body.copy()
    t = [313, 375, 415, 452, 495, 650]
    poses = [
        body[313, 29:],
        [0.26, -0.28, 0.0, -0.61, 0.05, 0, 0],
        [0.94, -0.37, 0, -1.03, 0, 0, 0],
        [0.94, -0.75, 0, 0.36, 0, 0, 0],
        [0.26, -0.34, 0, 0.80, 0, 0, 0],
        body[650, 29:],
    ]
    for i, (start, end) in enumerate(zip(t, t[1:])):
        c = np.arange(end - start)[:, None] / (end - start)
        u = (3 - 2 * c) * c * c
        target = (1 - u) * np.array(poses[i]) + u * np.array(poses[i + 1])
        b[start:end, 29:] += scale * (target - body[start:end, 29:])
    return b
