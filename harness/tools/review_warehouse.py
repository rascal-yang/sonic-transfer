"""Offline I04 phase audit. Distinguish force proof and geometric overlap in the source grip phase."""

import numpy as np
import mujoco as mj
from sonic_transfer.common import require, read, sha, digest, HAND, indices
from warehouse import bounds, LEAF, HANDLE, JOINT, HINGE_Y


def phase(m, x, h, source):
    n = len(x) - 1
    require(len(h) == n and n >= len(source) + 65, "warehouse clock")
    cmd = h[:, [10, 12]].mean(axis=1)
    actual = x[:-1, indices(m, HAND)[[10, 12]]].mean(axis=1)
    ref = np.zeros(n)
    ref[65 : 65 + len(source)] = source[:, [10, 12]].mean(axis=1)
    window = (cmd > 0.5) & (ref > 0.4) & (actual > 0.4)
    t = np.flatnonzero(window)
    j = m.joint(JOINT).qposadr[0]
    a = x[:, j]
    g = {m.geom(HANDLE).id, m.geom("I06_handle_base_contact").id}
    d = mj.MjData(m)
    aligned = []
    digits = set()
    for i in t:
        d.qpos[:] = x[i]
        mj.mj_fwdPosition(m, d)
        found = False
        for c in d.contact:
            u, v = c.geom
            if u in g:
                u, v = v, u
            name = m.body(m.geom_bodyid[u]).name
            if v in g and name.startswith("right_hand_") and c.dist <= c.includemargin:
                found = True
                digits.add(name.split("_")[2])
        if found:
            aligned.append(int(i))
    warnings = []
    if not len(t) or len(aligned) < 2 or a[aligned[0]] > 0.15 or a[t[-1] + 1] - a[t[0]] < 0.03:
        warnings.append("warehouse_handle_phase")
    return dict(
        warnings=warnings,
        grip_window_ticks=int(len(t)),
        first_grip=int(t[0]) if len(t) else None,
        last_grip=int(t[-1]) if len(t) else None,
        angle_at_grip=float(a[t[0]]) if len(t) else None,
        angle_gain_in_window=float(a[t[-1] + 1] - a[t[0]]) if len(t) else None,
        aligned_ticks=len(aligned),
        aligned_indices=aligned,
        digits=sorted(digits),
        first_aligned_angle=float(a[aligned[0]]) if aligned else None,
    )


def review(p, m, x, source, a):
    profile = read(p.parent / "profile.json")
    w = a["warehouse"]
    require(
        a["matched"]["warehouse"]
        and w == read(p / "result.json")["warehouse"]
        and not w["warnings"]
        and profile["runtime_task"] == "I06"
        and m.body(LEAF).mass[0] == 21.1,
        "factory evidence",
    )
    with np.load(p / "frames.npz") as z:
        v = z["qvel"]
    with np.load(p / "commands.npz") as z:
        h = z["hands"]
    require(
        digest(v) == a["velocity_sha"]
        and digest(h) == a["hand_sha"]
        and len(x) == len(source) + 66 + profile["tail"],
        "clock or input",
    )
    tail = bounds(m, x[-50:])[:, 2] - HINGE_Y
    speed = np.linalg.norm(v[-50:, :3], axis=1)
    require(
        min(tail) == w["tail_plane_min_m"] >= 0.08
        and max(speed) == w["tail_speed_peak"] <= 0.08
        and w["aperture_at_crossing"]
        and 65 <= w["handle_first"] < w["opened"] <= w["crossed"]
        and w["angle_at_handle"] <= 0.15,
        "entry gate",
    )
    result = phase(m, x, h, source)
    result.update(
        integration=a["integration_sha"],
        proof=w,
        tail=profile["tail"],
        reset_xy=read(p / "plan.json")["offset"],
    )
    return result
