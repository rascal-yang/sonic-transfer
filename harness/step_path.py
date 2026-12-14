"""Reconstruct alternating stationary stance feet from a 50 Hz pelvis route.

Kinematic reference only. Never writes simulator state at execution.
"""

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from sonic_transfer.common import BODY, indices, rot, yaw, require, norm
from clearance import profile


def walking(m, body, height, windows, period=25):
    b = body.copy()
    k = indices(m, BODY)
    d = mj.MjData(m)
    size = len(b)
    heading = gaussian_filter1d(np.unwrap(yaw(body[:, 3:7])), 7)
    line = gaussian_filter1d(body[:, :2], 7, axis=0)
    jac = np.zeros((2, 3, m.nv))
    log = []
    for start, stop in windows:
        require(0 < start - 30 < stop < stop + 30 < size, "window")
        # Smooth the sway from the source; model the lateral weight transfer
        # by moving both foot targets relative to the unchanged pelvis pose.
        edges = np.rint(np.linspace(start, stop, round((stop - start) / period) + 1)).astype(int)
        phase = np.interp(np.arange(size), edges, np.arange(len(edges)))
        env = profile(
            size, [(0, 0), (start - 25, 0), (start, 1), (stop, 1), (stop + 25, 0), (size - 1, 0)]
        )
        tangent = np.c_[np.cos(heading), np.sin(heading)]
        lateral = np.c_[-np.sin(heading), np.cos(heading)]
        sway = np.sin(np.pi * phase) * 0.042
        anchor = line + sway[:, None] * lateral
        # First right swing, then left. Keep each foot fixed through opposite swing.
        for side, name in enumerate(("left", "right")):
            ankle = m.body(name + "_ankle_roll_link").id
            geom = np.where((m.geom_bodyid == ankle) & (m.geom_size[:, 0] == 0.005))[0]
            require(len(geom) == 4, "sole")
            z = 0.005 - m.geom_pos[geom, 2].min()
            sign = 1 - 2 * side
            base = line + 0.033 * tangent + sign * 0.113 * lateral
            address = k[6 * side : 6 * side + 6]
            lo, hi = m.jnt_range[m.dof_jntid[address - 1]].T
            errors = []
            for i in np.flatnonzero(env):
                p = phase[i]
                swing = int(np.floor(p)) % 2 != side
                f = p % 1
                left = int(np.floor(p)) - (0.5 if swing else -0.5)
                t = np.interp([left, left + 2], np.arange(len(edges)), edges)
                t = np.rint(t).astype(int)
                mix = f * f * (3 - 2 * f) if swing else 0.0
                pt = (1 - mix) * base[t[0]] + mix * base[t[1]]
                aim = (1 - mix) * heading[t[0]] + mix * heading[t[1]] + sign * 0.08
                goal = Rotation.from_euler("z", aim).as_matrix()
                hop = height * np.sin(np.pi * f) ** 2 if swing else 0.0
                target = np.r_[pt - anchor[i], z + hop]
                d.qpos[:7] = [0, 0, 0.758, *body[i, 3:7]]
                d.qpos[k] = body[i, 7:]
                for j in range(9):
                    mj.mj_kinematics(m, d)
                    mj.mj_comPos(m, d)
                    dp = target - d.xpos[ankle]
                    dr = Rotation.from_matrix(goal @ d.xmat[ankle].reshape(3, 3).T).as_rotvec()
                    if j == 8 or (norm(dp) < 0.0001 and norm(dr) < 0.001):
                        break
                    mj.mj_jacBody(m, d, jac[0], jac[1], ankle)
                    J = np.vstack([jac[0], jac[1] * 0.16])[:, address - 1]
                    dq = np.linalg.solve(J.T @ J + np.eye(6) * 0.00015, J.T @ np.r_[dp, dr * 0.16])
                    d.qpos[address] = np.clip(d.qpos[address] + np.clip(dq, -0.22, 0.22), lo, hi)
                errors.append((norm(dp), norm(dr)))
                sl = slice(7 + 6 * side, 13 + 6 * side)
                b[i, sl] += env[i] * (d.qpos[address] - b[i, sl])
            log.append(
                dict(
                    foot=name,
                    edges=edges,
                    peak_ik_m_rad=np.max(errors, axis=0),
                    p95_ik_m_rad=np.percentile(errors, 95, axis=0),
                )
            )
    low, high = np.array([m.joint(n).range for n in BODY[:12]]).T
    require(np.all((b[:, 7:19] >= low) & (b[:, 7:19] <= high)), "leg bounds")
    return b, dict(
        windows=windows,
        period_ticks=period,
        swing_height=height,
        plans=log,
        peak_leg_rad_s=50 * abs(np.diff(b[:, 7:19], axis=0)).max(),
        joint_reference_p95=np.percentile(norm(b[:, 7:] - body[:, 7:]) / np.sqrt(29), 95),
    )


def paired(m, body, height):
    out, log = walking(m, body, height, [(298, 665), (773, 941)])
    require(
        max(max(item["peak_ik_m_rad"]) for item in log["plans"]) < 0.001
        and log["peak_leg_rad_s"] < 6
        and log["joint_reference_p95"] < 0.16,
        "invalid step plan",
    )
    return out, log


def diagnostics(m, x, body):
    path = norm(x[:, :2] - body[:, :2])
    ids = indices(m, BODY)[:12]
    d = mj.MjData(m)
    soles = []
    for name in ["left", "right"]:
        bid = m.body(name + "_ankle_roll_link").id
        soles.append(np.where((m.geom_bodyid == bid) & (m.geom_size[:, 0] == 0.005))[0])

    def heights(q):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        h = []
        for g in soles:
            foot = m.geom_bodyid[g[0]]
            h.append(
                d.xpos[foot, 2] + (m.geom_pos[g] @ d.xmat[foot].reshape(3, 3)[2]).min() - 0.005
            )
        return h

    high = np.array([heights(q) for q in x])
    sections = []
    for i, j in [
        (260, 309),
        (309, 404),
        (404, 475),
        (475, 658),
        (658, 718),
        (718, 773),
        (773, 941),
    ]:
        sections.append(
            dict(
                start=i,
                end=j,
                root=x[j, :3],
                target=body[j, :3],
                xy_error=path[j],
                leg_rms_rad=np.mean((x[i:j, ids] - body[i:j, 7:19]) ** 2) ** 0.5,
                foot_height_peak_m=high[i:j].max(0),
                foot_clear_ticks=(high[i:j] > 0.015).sum(0),
            )
        )

    def onset(threshold):
        a = np.flatnonzero(
            np.convolve((path[260:] > threshold).astype(int), np.ones(10), "valid") == 10
        )
        return 260 + int(a[0]) if a.size else None

    return dict(sections=sections, ten_ticks_over_10cm=onset(0.1), ten_ticks_over_20cm=onset(0.2))


def bin_geometry(m, x, row):
    """Audit conservative versus sampled cylinder envelope; never affects physical gates."""
    i = m.joint("payload_free").qposadr[0]
    u = x[-20:, i : i + 3]
    basis = rot(x[-20:, i + 3 : i + 7]).as_matrix()
    axis = basis[:, :, 2]
    c = row["bin_xy"]
    angles = np.arange(256) * (2 * np.pi / 256)
    env = []
    for radius, half, offset in [(0.029, 0.052, -0.023), (0.016, 0.023, 0.052)]:
        center = u + axis * offset
        extent = radius * norm(axis[:, :2]) + half * abs(axis[:, 2])
        upper = norm(center[:, :2] - c) + half * norm(axis[:, :2]) + radius
        ring = radius * np.c_[np.cos(angles), np.sin(angles), np.zeros(256)]
        pts = ring @ basis.transpose(0, 2, 1) + center[:, None]
        peak = max(
            norm((pts + sign * axis[:, None] * half)[:, :, :2] - c).max() for sign in [-1, 1]
        )
        env.append(
            dict(
                bottom_m=(center[:, 2] - extent).min(),
                top_m=(center[:, 2] + extent).max(),
                radial_bound_m=upper.max(),
                sampled_peak_m=peak,
                sampled_upper_m=peak + radius * (1 - np.cos(np.pi / 256)),
            )
        )
    return dict(envelopes=env, tail_motion_m=norm(u - u[-1]).max())
