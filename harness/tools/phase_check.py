from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiw_intake import *

m = mj.MjModel.from_xml_path(str(R))
d = mj.MjData(m)
a = np.load(Path(sys.argv[1]) / "input.npz")["body"]
for i in range(285, 681, 15):
    b = a[i]
    d.qpos[:7] = b[:7]
    d.qpos[indices(m, BODY)] = b[7:]
    mj.mj_forward(m, d)
    vals = []
    for k in ("left", "right"):
        o = d.body(k + "_ankle_roll_link")
        f = (m.geom_bodyid == o.id) & (m.geom_size[:, 0] == 0.005)
        vals.extend(np.r_[o.xpos[:2] - b[:2], d.geom_xpos[f, 2].min() - 0.005])
    print(i, np.round(b[:2], 2), np.round(vals, 3), np.round(b[[7, 8, 10, 13, 14, 16]], 2))
print(
    "range",
    a[310:650, 7:19].ptp(axis=0).round(2)
    if hasattr(a, "ptp")
    else np.ptp(a[310:650, 7:19], axis=0).round(2),
)
