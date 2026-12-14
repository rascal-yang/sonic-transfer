"""Check ankle, knee, and hand clearances along the reference with fixed proxies."""

from stance_path import *
from sonic_transfer.common import BODY, indices, HAND
from sonic_transfer.source import model

case = ROOT / "experiments/2026-12/13/20261213_2130_humano_replay/cases/hiw_8-11-lift-g78"
m = model(case)
d = mj.MjData(m)
a = np.load(case / "input.npz")
b = a["body"]
d.qpos[:] = a["initial"]
for i in range(550, 920, 20):
    d.qpos[:7] = b[i, :7]
    d.qpos[indices(m, BODY)] = b[i, 7:]
    d.qpos[indices(m, HAND)] = a["hands"][i]
    mj.mj_forward(m, d)
    hits = []
    for c in d.contact:
        parts = [m.body(m.geom_bodyid[g]).name for g in c.geom]
        if "bin" in parts or "table" in parts:
            hits.append((parts, round(c.dist, 3)))
    print(
        i,
        b[i, :2].round(2),
        d.body("right_wrist_yaw_link").xpos.round(2),
        d.body("left_knee_link").xpos.round(2),
        hits[:2],
    )
