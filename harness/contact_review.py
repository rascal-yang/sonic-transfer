"""Read-only contact diagnostics for a bottle with its long axis along local Z."""

import mujoco as mj
import numpy as np
from sonic_transfer.common import BODY, HAND, indices, norm, rot, require


def relative(m, x):
    d = mj.MjData(m)
    d.qpos[:] = x
    mj.mj_kinematics(m, d)
    b = m.body("right_wrist_yaw_link").id
    o = m.body("payload").id
    w = d.xmat[b].reshape(3, 3)
    return (
        w.T @ (d.xpos[o] - d.xpos[b]),
        w.T @ d.xmat[o].reshape(3, 3)[:, 2],
        d.xmat[o].reshape(3, 3)[:, 2].copy(),
        w.copy(),
    )


def template(m, z, ix):
    d = mj.MjData(m)
    q = d.qpos.copy()
    q[:3] = z["root_trans_offset"][ix]
    q[3:7] = np.roll(z["root_rot"][ix], 1)
    q[indices(m, BODY)] = z["dof"][ix]
    q[indices(m, HAND)] = z["hand_dof_pos"][ix][[2, 8, 12, 0, 6, 1, 7, 5, 11, 13, 3, 9, 4, 10]]
    q[-7:-4] = z["obj"][ix]
    q[-4:] = np.roll(z["quat"][ix], 1)
    return q


def summarize(m, row, x, h, sides, forces):

    if row.get("source") != "NVIDIA-GRAIL":
        return {}
    z = np.load(row["grail_data"])
    digit = np.asarray(sides)[:, 2:5]
    opposed = (digit[:, 0] > 0.1) & (digit[:, 1:].max(1) > 0.1)
    tick = np.flatnonzero(opposed)
    peak = int(np.argmax(forces[:, 0]))
    ix = indices(m, HAND)[7:]
    events = sorted(
        set(
            [
                row["closure"] + 65,
                peak // 4,
                *([tick[0] // 4, tick[-1] // 4] if tick.size else []),
                325,
                400,
                475,
                550,
                len(h) - 1,
            ]
        )
    )
    summary = []
    for n in events:
        if n >= len(h):
            continue
        q = x[n + 1]
        center, axis, world_axis, w = relative(m, q)
        ref = template(m, z, np.clip(round((n + 1 - 65) / 2), 0, len(z["obj"]) - 1))
        rc, ra, rw, rwrist = relative(m, ref)
        summary.append(
            dict(
                tick=int(n),
                z=q[-5],
                center_wrist=center,
                center_error_m=norm(center - rc),
                axis_wrist=axis,
                world_axis=world_axis,
                axis_rel_err=np.arccos(np.clip(ra @ axis, -1, 1)),
                wrist_err_rad=np.arccos(np.clip((np.trace(w.T @ rwrist) - 1) * 0.5, -1, 1)),
                target=h[n, 7:],
                measured=q[ix],
                source=ref[ix],
                digit_N=digit[4 * n : 4 * n + 4].max(0),
            )
        )
    return dict(
        peak_tick=peak // 4,
        peak_digit_N=digit[peak],
        opposed_first_last=[int(tick[0] // 4), int(tick[-1] // 4)] if tick.size else [],
        events=summary,
    )


def preflight(m, row, q, body, h):

    if row.get("source") != "NVIDIA-GRAIL":
        return {}
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    require(
        not d.warning.number.any()
        and all(
            c.dist >= -1e-4
            and set(m.geom_bodyid[c.geom]) == {m.body("table").id, m.body("payload").id}
            for c in d.contact
        )
        and np.isfinite(d.qacc).all()
        and abs(m.body("payload").mass[0] - 0.1) < 1e-8,
        "GRAIL initial",
    )
    ids = indices(m, HAND)[7:]
    z = np.load(row["grail_data"])
    dist = []
    for i in sorted({row["closure"] // 2 + v for v in [-6, 0, 5, 16, 51]} | {len(z["obj"]) - 5}):
        ref = template(m, z, i)
        a = relative(m, ref)
        d.qpos[:] = ref
        mj.mj_forward(m, d)
        dist.append(
            dict(
                source=i,
                center=a[0],
                axis=a[1],
                hand_ref=ref[ids],
                target=h[65 + 2 * i, 7:],
                bias_compensation_rad=d.qfrc_bias[ids - 1] / 1.5,
                contacts=int(d.ncon),
                max_penetration_m=max([0.0] + [-c.dist for c in d.contact]),
            )
        )
    return dict(
        reference=dist,
        actual_control="fixed generated hand commands, measured convergence and contact at admission; no event retiming or torque override",
    )
