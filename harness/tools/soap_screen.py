"""Source only. Estimate bottle axis by back-rotating vertical through the grasp.
Measure standing room and predicted release over the counter without stepping."""

import sys, tempfile, json
from pathlib import Path
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters import dojo, landmarks, world, indices, HAND, BODY, SCENES, import_bodies, read
from sonic_transfer.common import sha, now
import soap


def axis(m, r, a, b):
    d = mj.MjData(m)

    def frame(t):
        d.qpos[:7] = r[t, :7]
        d.qpos[indices(m, BODY)] = r[t, 7:]
        mj.mj_kinematics(m, d)
        return d.body("right_wrist_yaw_link").xmat.reshape(3, 3).copy()

    return np.mean([frame(a + dt) @ frame(b - dt).T[:, 2] for dt in range(5, 16)], axis=0)


def estimate(m, r, k, row, yaw):
    q = world(r, np.zeros(2), yaw)
    a, b = row["closure"], row["release"]
    p = landmarks(m, q, k)
    pinch = 0.5 * (p[:, 1, 3] + p[:, 1, 1:3].mean(1))
    src = np.median(pinch[a - 4 : a + 10], axis=0)
    xy = row["grasp_site"][:2] - src[:2]
    q[:, :2] += xy
    release = xy + np.median(pinch[b - 12 : b, :2], axis=0)
    d = mj.MjData(m)
    mj.mj_fwdPosition(m, d)
    edge = []
    for name in soap.COUNTERS:
        g = d.geom(name)
        rel = g.xmat.reshape(3, 3)[:2, :2].T @ (release - g.xpos[:2])
        edge.append(min(m.geom(name).size[:2] - abs(rel)))
    body = indices(m, BODY)
    hand = indices(m, HAND)
    sink = m.body(soap.SINK).id
    robot = m.body("pelvis").id
    overlaps = {}
    for t in range(0, len(q), 5):
        d.qpos[:7] = q[t, :7]
        d.qpos[body] = q[t, 7:]
        d.qpos[hand] = k[t]
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            x, y = m.geom_bodyid[c.geom]
            if m.body_rootid[x] == sink:
                x, y = y, x
            if m.body_rootid[x] != robot or m.body_rootid[y] != sink:
                continue
            link = m.body(x).name
            tag = "right_hand" if link.startswith("right_hand") else "body"
            overlaps[tag] = max(overlaps.get(tag, 0.0), -float(c.dist))
    return dict(
        yaw_deg=np.rad2deg(yaw),
        xy=xy.tolist(),
        reach=src[0] * -1,
        low_x=min(q[:, 0]),
        release=release.tolist(),
        margin=max(edge),
        body=overlaps.get("body", 0.0),
        hand=overlaps.get("right_hand", 0.0),
    )


def run():
    out = dict(start=now(), script=sha(__file__), rows=[])
    src = SCENES / "reference_apartment/scene_g1.xml"
    out["scene"] = sha(src)
    with tempfile.TemporaryDirectory() as temp:
        m = import_bodies(Path(temp), src, [soap.SINK, soap.BOTTLE])
        for ep in range(50):
            f, _, r, h, k = dojo("H05", ep)
            rec = dict(episode=ep, raw=sha(f))
            out["rows"].append(rec)
            try:
                spawn, row, _ = soap.configure(m, src, h)
            except ValueError as e:
                if not str(e).startswith("ambiguous soap grasp"):
                    raise
                rec["excluded"] = str(e)
                continue
            a, b = row["closure"], row["release"]
            v = axis(m, r, a, b)
            theta = np.arctan2(-v[0], -v[1])
            rec.update(
                closure=a,
                release=b,
                axis=v.tolist(),
                fixed=estimate(m, r, k, row, spawn["yaw"]),
                aligned=estimate(m, r, k, row, theta),
            )
            print(ep, round(np.rad2deg(theta), 1), flush=True)
    out.update(end=now())
    with open(sys.argv[1], "x") as stream:
        json.dump(out, stream, allow_nan=False, indent=1)


if __name__ == "__main__":
    run()
