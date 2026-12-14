"""Recheck right-hand carry and undisturbed release against exported pre-control poses."""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
import mujoco as mj
from sonic_transfer.common import sha, read, digest, require, rot, norm
from sonic_transfer.source import model
from openhlm import TOP, HEIGHT, HALF, PAD, RADIUS


def review(p, parquet):
    case = p.parent
    profile = read(case / "profile.json")
    proof = read(p / "replay.json")
    root = case.parents[1]
    require(
        profile["task"] == "redcan"
        and profile["proxy"]
        and profile["lane"] == "openhlm"
        and proof["exact"]
        and proof["certified"]
        and all(proof["matched"].values()),
        "proxy only",
    )
    hashes = read(root / "hashes.json")
    for f in [case / "profile.json", case / "scene.xml", Path(profile["raw"])]:
        require(sha(f) == hashes[str(f)], "input drift")
    m = model(case)
    d = mj.MjData(m)
    q = np.stack(pq.read_table(parquet, columns=["sim.qpos"])["sim.qpos"].to_numpy())
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    require(
        digest(x) == proof["trace_sha"]
        and np.array_equal(x[:-1], q[:, : m.nq])
        and len(x) == profile["ticks"] + 1,
        "trace or export",
    )
    start = m.joint("payload_free").qposadr[0]
    initial = np.array(profile["initial"])
    initial[start : start + 2] += read(p / "plan.json")["offset"]
    require(np.array_equal(initial, x[0]), "reset change")
    obj = x[:, start : start + 7]
    cos = rot(obj[:, 3:7]).as_matrix()[:, 2, 2]
    tilt = np.arccos(np.clip(cos, -1, 1))
    margin = (PAD - abs(obj[:, :2] - profile["pad_xy"])).min(1) - RADIUS - HALF * np.sin(tilt)
    c, j = 65 + profile["closure"], 65 + profile["release"]
    a = m.geom("can").id
    opposed = np.zeros(len(x), bool)
    support = opposed.copy()
    robot = opposed.copy()
    others = {}
    for i, state in enumerate(x):
        d.qpos[:] = state
        mj.mj_fwdPosition(m, d)
        links = set()
        for con in d.contact:
            u, v = con.geom
            if con.dist > con.includemargin or a not in (u, v):
                continue
            target = v if u == a else u
            if target == m.geom("orange_pad").id:
                support[i] = True
            body = m.geom_bodyid[target]
            if m.body_rootid[body] == m.body("pelvis").id:
                links.add(m.body(body).name)
        robot[i] = bool(links)
        digits = {s.split("_")[2] for s in links if s.startswith("right_hand_")}
        opposed[i] = "thumb" in digits and bool(digits & {"index", "middle"})
        for s in links:
            if not s.startswith("right_hand_"):
                others[s] = others.get(s, 0) + 1
    lift = obj[:, 2] - TOP - HALF
    airborne = (lift > 0.045) & (np.arange(len(x)) >= c - 30) & (np.arange(len(x)) <= j)
    first = np.flatnonzero(airborne)[0]
    last = np.flatnonzero(airborne)[-1]
    post = slice(j + 45, None)
    stable = (
        support[post]
        & (margin[post] > 0)
        & (abs(lift[post] - HEIGHT) < 0.005)
        & (tilt[post] < 0.15)
    )
    return dict(
        integration=proof["integration_sha"],
        training_allowed=False,
        frames=len(x) - 1,
        elevated_ticks=int(airborne.sum()),
        opposed_elevated_ticks=int(opposed[airborne].sum()),
        first_elevated=int(first),
        last_elevated=int(last),
        aligned_over_pad=int((opposed & (margin > 0))[j - 40 : j + 15].sum()),
        incidental_contacts=others,
        late_robot_contacts=int(robot[post].sum()),
        post_release_ticks=len(stable),
        stable_pad_ticks=int(stable.sum()),
        post_release_max_tilt_deg=float(np.degrees(tilt[post].max())),
        post_release_min_margin=float(margin[post].min()),
        post_release_drift_m=float(norm(obj[post, :3] - obj[j + 45, :3]).max()),
        first_pad_contact=int(np.flatnonzero(support)[0]),
        exact_source_hand_available=False,
    )


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), Path(sys.argv[2]))))
