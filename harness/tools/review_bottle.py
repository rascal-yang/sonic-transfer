"""Read-only audit. Check measured GRAIL terminal contact geometry independently of force logs."""

import numpy as np
import mujoco as mj
from pathlib import Path
from sonic_transfer.common import read, require, digest, sha, rot


def review(p, m, x, a):
    row = read(p.parent / "profile.json")
    hashes = read(p.parents[2] / "hashes.json")
    source = Path(row["grail_data"])
    require(
        row["source"] == "NVIDIA-GRAIL"
        and sha(source) == hashes[str(source)]
        and a["trace_sha"] == digest(x)
        and len(x) == a["frames"] + 1
        and a["matched"]["force_sha"],
        "GRAIL trace",
    )
    with np.load(source) as z:
        axis = rot(np.roll(z["quat"][-1], 1)).as_matrix()[:, 2]
        end_z = z["obj"][-1, 2]
        start = z["obj"][0].copy()
        require(
            abs(float(z["clearance"])) <= 0.0001
            and z["fps"] == 25
            and np.allclose(axis, row["source_end_axis"], atol=1e-12, rtol=0)
            and end_z == row["source_end_z"],
            "GRAIL targets",
        )
    j = m.joint("payload_free").qposadr[0]
    initial = np.asarray(row["initial"], dtype=float).copy()
    shift = np.asarray(read(p / "plan.json")["offset"], dtype=float)
    require(
        shift.shape == (2,) and np.linalg.norm(start - initial[j : j + 3]) < 1e-6,
        "GRAIL initial object",
    )
    initial[j : j + 2] += shift
    require(np.array_equal(initial, x[0]), "unexpected reset change")
    obj = m.body("payload").id
    wrist = m.body("right_wrist_yaw_link").id
    d = mj.MjData(m)
    contacts = []
    other = []
    centers = []
    axes = []
    for q in x[-51:]:
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        local = d.xmat[wrist].reshape(3, 3).T
        centers.append(local @ (d.xpos[obj] - d.xpos[wrist]))
        axes.append(local @ d.xmat[obj].reshape(3, 3)[:, 2])
        names = set()
        for c in d.contact:
            u, v = m.geom_bodyid[c.geom]
            if v == obj:
                u, v = v, u
            if u == obj and c.dist <= c.includemargin:
                names.add(m.body(v).name)
        contacts.append(
            any(n.startswith("right_hand_thumb") for n in names)
            and any(n.startswith(("right_hand_index", "right_hand_middle")) for n in names)
        )
        other.append(
            sorted(n for n in names if not n.startswith(("right_hand_", "right_wrist_yaw_link")))
        )
    tail = x[-50:, j : j + 7]
    err = np.arccos(np.clip(rot(tail[:, 3:]).as_matrix()[:, :, 2] @ axis, -1, 1))
    dz = abs(tail[:, 2] - end_z)
    require(
        abs(err.max() - a["axis_error_rad"]["maximum"]) < 1e-9
        and abs(dz.max() - a["height_error_m"]["maximum"]) < 1e-9,
        "GRAIL target error",
    )
    flags = []
    if not contacts[-1] or any(other[-50:]):
        flags.append("bottle_terminal_geometry")
    require(
        40 <= a["final_opposed"] <= 50
        and err.max() <= 0.65
        and dz.max() <= 0.15
        and min(tail[:, 2] - start[2]) >= 0.15
        and np.ptp(tail[-25:, 2]) < 0.06,
        "GRAIL acceptance",
    )
    return dict(
        integration=a["integration_sha"],
        reset_xy_m=shift.tolist(),
        start_y_m=row.get("start_y", 0),
        right_shoulder_roll_prep_rad=-0.01 * row.get("roll_prep", 0),
        right_elbow_prep_rad=-0.01 * row.get("bend", 0),
        min_lift_m=float(tail[:, 2].min() - start[2]),
        max_axis_error_rad=float(err.max()),
        max_height_error_m=float(dz.max()),
        tail_span_m=float(np.ptp(tail[-25:, 2])),
        force_opposed_ticks=a["final_opposed"],
        geometry_opposed_ticks=sum(contacts[-50:]),
        terminal_opposition=contacts[-1],
        other_contacts=sorted(set(n for s in other[-50:] for n in s)),
        wrist_relative_shift_last_half_s_m=float(np.linalg.norm(centers[-1] - centers[-26])),
        wrist_relative_axis_last_half_s_rad=float(np.arccos(np.clip(axes[-1] @ axes[-26], -1, 1))),
        warnings=flags,
    )
