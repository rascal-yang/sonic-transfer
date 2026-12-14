import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiw_intake import *

p = Path(sys.argv[1])
z = np.load(p / "input.npz")
m = model(p)
d = mj.MjData(m)


def evaluate(q):
    d.qpos[:7] = q[:7]
    d.qpos[indices(m, BODY)] = q[7:]
    mj.mj_forward(m, d)
    hits = [
        (m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name, round(c.dist, 3))
        for c in d.contact
        for a, b in [c.geom]
        if not 0 in m.geom_bodyid[c.geom]
    ]
    return np.array(
        [d.body(k + "_hand_index_1_link").xpos.copy() for k in ["left", "right"]]
    ).round(2).flatten(), hits


if __name__ == "__main__":
    for i in [0, 30, 40, 45, 50, 55, 60, 65]:
        q = z["body"][i]
        print(i, q[22:].round(2), *evaluate(q))
    for j in [-0.4, -0.8, -1.2, -1.6]:
        q = z["body"][0]
        q[[25, 32]] = j
        print(j, *evaluate(q))
