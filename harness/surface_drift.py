"""Signed displacement of touching material points on a static support. No physics steps."""

import mujoco as mj
import numpy as np
from sonic_transfer.common import require


def drift(m, x, body, support):
    obj = m.body(body).id
    base = m.body(support).id
    require(
        m.body_weldid[base] == 0 and x.shape[1] == m.nq and np.isfinite(x).all(),
        "static support and pose",
    )
    d = mj.MjData(m)
    active = np.zeros(len(x), bool)
    step = np.zeros((len(x), 3))
    distance = np.zeros(len(x))
    previous = None
    for t, q in enumerate(x):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        points = [
            (c.pos.copy(), c.frame[:3].copy())
            for c in d.contact
            if c.dist <= c.includemargin and set(m.geom_bodyid[c.geom]) == {obj, base}
        ]
        active[t] = bool(points)
        if not points:
            previous = None
            continue
        center = d.xpos[obj].copy()
        R = d.xmat[obj].reshape(3, 3).copy()
        if previous is not None:
            old, old_R, p, n = previous
            v = (p - old) @ (R @ old_R.T - np.eye(3)).T + center - old
            tangent = v - (v * n).sum(axis=1, keepdims=True) * n
            step[t] = np.median(tangent, axis=0)
            distance[t] = np.median(np.linalg.norm(tangent, axis=1))
        previous = center, R, *map(np.stack, zip(*points))
    return active, step, distance


def compensate(active, steps, lift, release, gain, anchor=0.0):
    """Pre-position along the line of slip and decay toward the unchanged release."""
    from scipy.ndimage import gaussian_filter1d

    require(
        0 < lift < release < len(steps) - 1 and not active[lift] and 0 < gain <= 1, "drift window"
    )
    idx = np.flatnonzero(active[lift:release])
    require(len(idx) > 1 and idx[0] >= 25, "no placement after free flight")
    start = int(lift + idx[0])
    delta = steps[start + 1 : release + 1, :2].sum(axis=0)
    length = float(np.linalg.norm(delta))
    require(0.005 < length < 0.12, "unreliable planar drift")
    unit = np.r_[delta / length, 0.0]
    # Translation cancels the projected remaining travel, preserving the terminal pose.
    travel = np.cumsum(steps @ unit)
    profile = gaussian_filter1d(travel[release] - travel, sigma=6)
    if anchor:
        require(0 < anchor <= 1 and len(steps) > release + 65, "anchor")
        profile -= length * anchor
        ticks = [
            0,
            lift,
            start - 5,
            *range(start + 7, release - 8, 12),
            release,
            release + 36,
            release + 64,
            len(steps) - 1,
        ]
        knots = [
            (int(t), float(gain * profile[min(t, release)]) if lift < t <= release + 36 else 0.0)
            for t in ticks
        ]
        return (
            knots,
            unit,
            dict(
                lift=lift,
                touchdown=start,
                release=release,
                planar_m=delta.tolist(),
                fraction=gain,
                anchor=anchor,
            ),
        )
    ticks = [0, lift, start - 5, *range(start + 7, release - 8, 12), release, len(steps) - 1]
    knots = [(int(t), float(gain * profile[t]) if lift < t < release else 0.0) for t in ticks]
    return (
        knots,
        unit,
        dict(lift=lift, touchdown=start, release=release, planar_m=delta.tolist(), fraction=gain),
    )


def retarget(parent, m, body, row, gain, anchor=0.0):
    from sonic_transfer.common import read, digest
    from tools.contact_quality import measure
    from clearance import vertical

    selected = read(parent / "done.json")["selected"]
    require(selected, "certified parent required")
    p = parent / selected
    with np.load(p / "frames.npz") as data:
        x = data["qpos"]
    require(
        read(p / "replay.json")["trace_sha"] == digest(x) and len(x) == len(body), "trace identity"
    )
    active, steps, distance = drift(m, x, row["target"], "left_bath_sink")
    result = measure(m, row, x)
    require(abs(distance.sum() - result["pickup"]["tangent_m"]) < 1.0e-10, "sliding gate mismatch")
    knots, direction, metrics = compensate(
        active, steps, result["lift"], row["release"] + 65, gain, anchor
    )
    out, log = vertical(
        m, body, dict(left=[(0, 0), (len(body) - 1, 0)], right=knots), direction=direction
    )
    require(
        np.array_equal(out[:, :29], body[:, :29])
        and np.array_equal(
            out[metrics["release"] + (64 if anchor else 0) :],
            body[metrics["release"] + (64 if anchor else 0) :],
        )
        and np.array_equal(out[: metrics["lift"] + 1], body[: metrics["lift"] + 1]),
        "right arm correction window",
    )
    log.update(direction_world=direction.tolist(), drift=metrics)
    return out, log


def standoff(m, body, hands, release, cm):
    """Lower toward the stable upright grasp, then bound wrist descent during withdrawal."""
    from adapters import landmarks
    from clearance import profile, vertical
    from scipy.ndimage import gaussian_filter1d

    n = len(body)
    require(cm in (95, 97, 99, 101, 103, 105) and n > release + 50 and release > 400, "standoff")
    z = landmarks(m, body, np.vstack((hands, hands[-1])))[:, 1, 0, 2]
    # The fitted stable grasp is 0.953 m high on a 0.845 m counter. Subtract
    # 15 mm of preload. Allow slightly more descent only after release.
    t = release
    guard = [
        (0, 0.0),
        (t - 346, 0.0),
        (t - 300, cm * 0.01),
        (t - 113, cm * 0.01),
        (t - 20, 0.938),
        (t + 5, 0.938),
        (t + 32, 0.920),
        (n - 1, 0.920),
    ]
    dz = gaussian_filter1d(np.maximum(0.0, profile(n, guard) - z), 4)
    ticks = [0, *range(t - 365, n - 4, 6), n - 1]
    knots = [(i, float(dz[i])) for i in ticks]
    out, log = vertical(
        m, body, dict(left=[(0, 0), (n - 1, 0)], right=knots), direction=np.array([0.0, 0.0, 1.0])
    )
    require(
        np.array_equal(out[:, :29], body[:, :29])
        and np.array_equal(out[: t - 365], body[: t - 365]),
        "right wrist scope",
    )
    actual = landmarks(m, out, np.vstack((hands, hands[-1])))[:, 1, 0, 2]
    log.update(
        guard=guard,
        command_max_m=float(dz.max()),
        release_ref_z_before_after=[float(z[t]), float(actual[t])],
        low_tail=float(actual[t:].min()),
    )
    return out, log


def brake(m, body, row, reference, pct):
    """Oppose accumulated support drift after touchdown, with a fixed release offset."""
    from sonic_transfer.common import read, digest
    from clearance import vertical
    from tools.contact_quality import measure

    require(pct in (50, 75, 100, 125, 150, 175, 200), "brake gain")
    proof = read(reference / "replay.json")
    with np.load(reference / "frames.npz") as z:
        x = z["qpos"]
    require(
        proof["certified"]
        and proof["exact"]
        and all(proof["matched"].values())
        and digest(x) == proof["trace_sha"]
        and len(x) == len(body),
        "drift evidence",
    )
    active, steps, distance = drift(m, x, row["target"], "left_bath_sink")
    report = measure(m, row, x)
    require(abs(distance.sum() - report["pickup"]["tangent_m"]) < 1e-10, "counter evidence")
    knots, direction, metrics = compensate(
        active, steps, report["lift"], row["release"] + 65, 1.0, 1.0
    )
    knots = [(t, pct / 100 * v) for t, v in knots if t <= metrics["release"]]
    knots.append((len(body) - 1, knots[-1][1]))
    require(max(abs(v) for t, v in knots) <= 0.10, "outside compensation range")
    out, log = vertical(
        m, body, dict(left=[(0, 0), (len(body) - 1, 0)], right=knots), direction=direction
    )
    require(
        np.array_equal(out[: metrics["lift"] + 1], body[: metrics["lift"] + 1])
        and np.array_equal(out[:, :29], body[:, :29]),
        "brake window",
    )
    log.update(
        direction_world=direction.tolist(),
        reference=str(reference),
        baseline_drift=metrics,
        percent=pct,
    )
    return out, log


def contact_windows(m, x, row, contact):
    """Compact fixed-time audit against a homologous placement for the same source."""
    active, steps, distance = drift(m, x, row["target"], "left_bath_sink")
    require(
        abs(distance.sum() - contact["pickup"]["tangent_m"]) < 1e-10, "counter diagnostic mismatch"
    )
    cuts = [0, row["closure"] + 65, 1013, 1105, 1160, row["release"] + 65, len(x) - 1]
    require(all(i < j for i, j in zip(cuts, cuts[1:])), "counter events")
    spans = []
    for a, b in zip(cuts, cuts[1:]):
        spans.append(
            dict(
                begin=a,
                end=b,
                observations=int(active[a : b + 1].sum()),
                slide_m=float(distance[a + 1 : b + 1].sum()),
                net_m=steps[a + 1 : b + 1].sum(0).tolist(),
            )
        )
    return spans
