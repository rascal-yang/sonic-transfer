"""Conservative publication checks independent of the historical lift task gates."""

import numpy as np
from sonic_transfer.common import require, rot


def audit(m, x):
    j = m.joint("H_carton_free").qposadr[0]
    q = x[:, j + 3 : j + 7]
    require(
        len(q) > 50 and np.isfinite(q).all() and np.max(abs(np.linalg.norm(q, axis=1) - 1)) < 1e-5,
        "carton posture",
    )
    R = rot(q).as_matrix()
    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    require(tilt[0] < 0.01, "carton start tilt")
    max_angle = float(tilt.max())
    return dict(
        peak_deg=max_angle,
        peak_tick=int(np.argmax(tilt)),
        last_second_peak_deg=float(tilt[-50:].max()),
        end_deg=float(tilt[-1]),
        over45_count=int((tilt > 45).sum()),
        warnings=["carton_tilt"] if max_angle > 45 else [],
    )


def terminal(m, x, replay):
    """Recheck each post-step state of the last second. No dynamics or force estimates."""
    from collections import Counter
    import mujoco as mj

    require(len(x) > 50 and np.isfinite(x[-50:]).all(), "carton terminal states")
    box = m.body("H_carton").id
    ids = np.flatnonzero(m.geom_bodyid == box)
    require(
        len(ids) == 2 and all(m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX for i in ids),
        "carton geometry",
    )
    d = mj.MjData(m)
    contacts = Counter()
    both = []
    extras = []
    clearance = []
    for q in x[-50:]:
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        clearance.append(
            min(
                d.geom_xpos[g, 2] - abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                for g in ids
            )
            - 0.76
        )
        names = set()
        for c in d.contact:
            if c.dist > 0:
                continue
            a, b = m.geom_bodyid[c.geom]
            if b == box:
                a, b = b, a
            if a == box:
                names.add(m.body(b).name)
        contacts.update(sorted(names))
        both.append(
            all(
                any(n.startswith(side + "_hand_") or n == side + "_wrist_yaw_link" for n in names)
                for side in ("left", "right")
            )
        )
        extras.append(
            any(
                not n.startswith(("right_hand_", "left_hand_"))
                and n not in ("left_wrist_yaw_link", "right_wrist_yaw_link")
                for n in names
            )
        )
    require(
        abs(min(clearance) - replay["min_tail"]) < 1e-6
        and abs(clearance[-1] - replay["end"]) < 1e-6,
        "carton clearance drift",
    )
    flags = []
    if min(clearance) < 0.05 or sum(both) < 45 or not both[-1] or any(extras):
        flags.append("terminal_carton_support")
    return dict(
        bilateral_ticks=sum(both),
        other_ticks=sum(extras),
        last_bilateral=both[-1],
        min_clearance_m=float(min(clearance)),
        links=dict(contacts),
        warnings=flags,
    )
