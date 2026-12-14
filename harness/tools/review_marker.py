"""Independent marker diagnostic on verified pre-control states plus terminal state."""

import mujoco as mj
import numpy as np
from sonic_transfer.common import require, rot, digest


def review(m, x, replay):
    require(digest(x) == replay["trace_sha"] and len(x) == replay["frames"] + 1, "marker trace")
    ids = np.flatnonzero(m.geom_bodyid == m.body("O11").id)
    require(len(ids) == 2, "marker geometry")
    d = mj.MjData(m)
    j = m.joint("O11_free").qposadr[0]
    wrist = m.body("right_wrist_yaw_link").id
    axis = rot(x[:, j + 3 : j + 7]).as_matrix()[:, :, 0]
    centers = []
    axes = []
    heights = []
    grips = []
    env = []
    for i, q in enumerate(x):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        mat = d.xmat[wrist].reshape(3, 3).T
        centers.append(mat @ (d.xipos[m.body("O11").id] - d.xpos[wrist]))
        axes.append(mat @ axis[i])
        heights.append(
            min(
                d.geom_xpos[g, 2] - abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                for g in ids
            )
            - 0.75
        )
        contacts = []
        for c in d.contact:
            if c.dist > 0:
                continue
            a, b = c.geom
            if b in ids:
                a, b = b, a
            if a in ids:
                contacts.append(m.body(int(m.geom_bodyid[b])).name)
        grips.append(
            any("right_hand_thumb" in b for b in contacts)
            and any("right_hand_index" in b or "right_hand_middle" in b for b in contacts)
        )
        env.append(any("hand" not in b for b in contacts))
    require(abs(heights[-1] - replay["end"]) < 1e-8, "geometry")
    centers, axes = np.array(centers), np.array(axes)

    def change(a, b):
        return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))

    m25 = min(heights[-25:])
    count = sum(grips[-25:])
    flags = []
    if m25 < 0.03 or any(env[-25:]) or not grips[-1]:
        flags.append("terminal_marker_contact_review")
    return dict(
        integration=replay["integration_sha"],
        last_25_min_clearance_m=float(m25),
        end_clearance_m=float(heights[-1]),
        last_25_opposition_geometry=count,
        final_opposition=grips[-1],
        last_25_other_contacts=sum(env[-25:]),
        final_0_5s_wrist_relative_COM_delta_m=float(np.linalg.norm(centers[-1] - centers[-26])),
        final_0_5s_wrist_relative_axis_delta_deg=change(axes[-1], axes[-26]),
        final_0_1s_wrist_relative_COM_delta_m=float(np.linalg.norm(centers[-1] - centers[-6])),
        final_0_1s_wrist_relative_axis_delta_deg=change(axes[-1], axes[-6]),
        world_axis_start_to_end_deg=change(axis[0], axis[-1]),
        hold_intervals=replay.get("hold_intervals"),
        warnings=flags,
    )


def placement(m, initial, executed, offset):
    """Check the exact marker-only translation from the frozen local reset."""
    i = m.joint("O11_free").qposadr[0]
    before = np.asarray(initial, dtype=float)
    xy = np.asarray(offset, dtype=float)
    require(xy.shape == (2,) and np.isfinite(xy).all() and before.shape == (m.nq,), "marker offset")
    expected = before.copy()
    expected[i : i + 2] += xy
    require(np.array_equal(expected, executed), "unexplained reset change")
    return dict(
        reset_delta_xy_m=xy.tolist(),
        reset_distance_m=float(np.linalg.norm(xy)),
        original_local_xy=bool(np.array_equal(before, executed)),
    )
