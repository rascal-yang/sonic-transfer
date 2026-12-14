"""Offline contact audit of the historical LocoManiLab transfers."""

from pathlib import Path
import sys, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters import locobuild, model
from sources import DAY, LID, HINGE
from tools.training import loco_hands
from sonic_transfer.common import digest, read, require
from gates import shape
import numpy as np, mujoco as mj

base = DAY / "20261213_1651_multi_sonic_humano"


def inspect(lane):
    case = base / "cases" / lane
    p = case / "try00"
    a = read(p / "result.json")
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        profile, q, b, h = locobuild(t, lane)
        pose = np.load(t / "reference.npz")["pose"]
        actual = loco_hands(Path(profile["raw"]), pose)
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    require(a["trace_sha"] == digest(x), "trace")
    m = model(case)
    d = mj.MjData(m)
    err, flags = shape(m, pose, actual, x)
    print(lane, flags, {k: round(v["p95"], 3) for k, v in err.items()})
    names = [m.body(i).name for i in m.geom_bodyid]
    rob = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    groups = {}
    for i, row in enumerate(x):
        d.qpos[:] = row
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            u, v = c.geom
            if not rob[u]:
                u, v = v, u
            if not rob[u] or rob[v] or names[v] == "world" or c.dist > c.includemargin:
                continue
            groups.setdefault((names[u], names[v]), []).append((c.dist, i, *c.frame[:3], *c.pos))
    print("close", a["closed_at"], "first", a["first_touch"])
    for (u, v), samples in sorted(groups.items(), key=lambda r: min(r[1])):
        print(
            u,
            v.split("_")[0] if v != LID else "LID",
            samples[0][1],
            samples[-1][1],
            len(samples),
            np.round(min(samples), 4),
        )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        inspect(key)
