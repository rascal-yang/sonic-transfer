"""Compare source and controller grasp geometry without simulation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external import *
from sonic_transfer.common import ROOT

p = ROOT / "experiments/2026-12/13/20261213_2051_humano_replay/cases/sample_trash_wbc"
r, h, k = real("trash")
m = model(p)
b = np.load(p / "input.npz")
u = b["body"]
w = b["hands"]
d = mj.MjData(m)
pt = landmarks(m, r, k)[:, 0, 1:]
tab = pq.read_table(F / "trash/episode_000000.parquet")
stage = np.array(tab["task_index"])
print("phase changes from source", np.flatnonzero(np.diff(stage)) + 1)
for i in [
    35,
    65,
    90,
    99,
    120,
    180,
    260,
    320,
    380,
    410,
    450,
    475,
    500,
    525,
    545,
    555,
    560,
    565,
    575,
    590,
    610,
    630,
    665,
    700,
    750,
    810,
    910,
    1000,
    1100,
    1200,
    1280,
    1340,
    1390,
    1451,
    1500,
    1560,
    1650,
]:
    q = u[i]
    j = i - 65
    d.qpos[:7] = q[:7]
    d.qpos[indices(m, BODY)] = q[7:]
    d.qpos[indices(m, HAND)] = k[max(0, j)]
    mj.mj_forward(m, d)
    hits = [
        (m.body(m.geom_bodyid[g]).name, m.body(m.geom_bodyid[t]).name, round(c.dist, 3))
        for c in d.contact
        for g, t in [c.geom]
        if m.geom_bodyid[g] and m.geom_bodyid[t]
    ]
    print(
        i,
        stage[max(j, 0)],
        q[:3].round(2),
        round(float(yaw(q[3:7])), 2),
        pt[max(j, 0)].mean(0).round(3),
        q[[10, 16, 21, 23, 30]].round(2),
        hits[:2],
    )
    if i in [99, 545, 560, 575, 610, 810, 1451]:
        print(
            "p",
            pt[j].round(3),
            "cmd",
            w[i, :7].round(2),
            "obs",
            k[j, :7].round(2),
            "wrist",
            d.body("left_wrist_yaw_link").xmat.reshape(3, 3).round(2),
        )
