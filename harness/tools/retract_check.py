from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiw_intake import *
from clearance import profile

f = Path(sys.argv[1])
m = model(f)
d = mj.MjData(m)
z = np.load(f / "input.npz")


def check(j, q):
    b = q.copy()
    b[0:2] = [-0.045, -0.02]
    d.qpos[:7] = b[:7]
    d.qpos[indices(m, BODY)] = b[7:]
    mj.mj_forward(m, d)
    bad = [
        (m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name, c.dist)
        for c in d.contact
        for a, b in [c.geom]
        if not 0 in m.geom_bodyid[c.geom]
    ]
    return (
        d.body("right_wrist_yaw_link").xpos.copy(),
        d.body("right_hand_middle_1_link").xpos.copy(),
        [h for h in bad if "right_" in str(h) and "payload" not in h],
    )


for p, e in [(0, 0), (0.3, -0.64), (0.48, -0.72), (0.6, -0.76), (0.72, -1.02), (0.32, -0.2)]:
    print("mod", p, e)
    for i in [360, 400, 440, 550, 630, 685]:
        b = z["body"][i]
        b[29] += p
        b[32] += e
        w, t, h = check(i, b)
        print(i, w.round(2), t.round(2), str(h[:1])[:85])
from clearance import withdraw

for scale in [0.9, 0.95, 1.0]:
    b = withdraw(z["body"], scale)
    lo, hi = np.array([m.joint(n).range for n in BODY[22:]]).T
    print("limit", scale, np.max(np.maximum(lo - b[:, 29:], b[:, 29:] - hi)))
    hits = []
    for i in range(313, 510):
        w, t, h = check(i, b[i])
        hits.extend([(i, a) for a in h])
    print(
        "hits",
        len(hits),
        sorted([k for k in hits if "table" in k[1]], key=lambda c: c[1][-1])[:1],
        sorted(hits, key=lambda c: c[1][-1])[:1],
    )
