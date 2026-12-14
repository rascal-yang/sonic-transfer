"""Compare target door landmarks to recorded robot states without dynamics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import LID, HINGE
from sonic_transfer.source import model
from sonic_transfer.common import digest, read, require, BODY, HAND, indices
import numpy as np, mujoco as mj

p = Path(sys.argv[1])
m = model(p.parent)
d = mj.MjData(m)
x = np.load(p / "frames.npz")["qpos"]
z = np.load(p.parent / "input.npz")
require(digest(x) == read(p / "result.json")["trace_sha"], "trace")
j = m.joint(HINGE).qposadr[0]
lid = m.body(LID).id
print("mass", m.body_mass[lid], m.body_inertia[lid], m.body_ipos[lid])
idx = np.flatnonzero(m.geom_bodyid == lid)[0]
mesh = m.geom_dataid[idx]
st = m.mesh_vertadr[mesh]
v = m.mesh_vert[st : st + m.mesh_vertnum[mesh]]
for f in [1, 0.85, 0.7, 0.55, 0.4, 0.2]:
    d.qpos[:] = x[0]
    d.qpos[j] = -1.51844 * f
    mj.mj_fwdPosition(m, d)
    w = v @ d.geom_xmat[idx].reshape(3, 3).T + d.geom_xpos[idx]
    print(f, np.round(w.min(0), 3), np.round(w.max(0), 3))
side = sys.argv[2]
ids = [
    m.body(side + "_" + k + "_link").id
    for k in ("wrist_yaw", "hand_middle_1", "hand_index_1", "elbow")
]
print("tick, hinge, wrist, middle, index, elbow, ref wrist, ref middle")
for t in range(*map(int, sys.argv[3:])):
    d.qpos[:] = x[t]
    mj.mj_kinematics(m, d)
    obs = d.xpos[ids].flatten()
    d.qpos[:7] = z["body"][t, :7]
    d.qpos[indices(m, BODY)] = z["body"][t, 7:]
    d.qpos[indices(m, HAND)] = z["hands"][t]
    mj.mj_kinematics(m, d)
    print(
        t, " ".join(f"{a:.2f}" for a in np.r_[-x[t, j] / 1.51844, obs, d.xpos[ids[:2]].flatten()])
    )
