"""Measure fixture clearances and contacts in the archived scene without stepping."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import LID, HINGE
from sonic_transfer.source import model
from sonic_transfer.common import digest, read, require
import numpy as np, mujoco as mj

p = Path(sys.argv[1])
m = model(p.parent)
d = mj.MjData(m)
x = np.load(p / "frames.npz")["qpos"]
require(digest(x) == read(p / "result.json")["trace_sha"], "trace")
j = m.joint(HINGE).qposadr[0]
lid = m.body(LID).id
print("hinge", m.joint(HINGE).range, "axis", m.joint(HINGE).axis)
for i in [0, int(x[:, j].argmax()), 500, len(x) - 1]:
    d.qpos[:] = x[i]
    mj.mj_fwdPosition(m, d)
    print(
        "tick", i, "angle", d.qpos[j], "pelvis, hinge, axis", d.qpos[:3], d.xanchor[-1], d.xaxis[-1]
    )
    for k, b in enumerate(m.geom_bodyid):
        if m.body(b).name.startswith("crapper_") and (i == 0 or b == lid):
            print(
                k,
                b,
                m.geom_group[k],
                d.geom_xpos[k].round(3),
                m.geom_size[k].round(3),
                m.geom_contype[k],
                m.geom_conaffinity[k],
            )
    for c in d.contact:
        if lid in m.geom_bodyid[c.geom]:
            print(c.geom, round(c.dist, 6), c.pos.round(3), c.frame[:3].round(3))
