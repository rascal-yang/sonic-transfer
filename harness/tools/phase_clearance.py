"""Use the actual collision model on reference frames. No integration."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import DAY
from bag import mj, transform, indices, model, BODY, HAND, read, np


def inspect(p, value):
    row = read(p / "profile.json")
    z = np.load(p / "input.npz")
    m = model(p)
    x, h = transform(m, z["body"], z["hands"], row, dict(factor="spread", value=value))
    bid, hid = indices(m, BODY), indices(m, HAND)
    d = mj.MjData(m)
    d.qpos[:] = z["initial"]
    finger = [
        i
        for i, k in enumerate(m.geom_bodyid)
        if m.body(k).name.startswith("left_hand") and m.geom_contype[i]
    ]
    hip = [
        i
        for i, k in enumerate(m.geom_bodyid)
        if m.body(k).name.startswith("left_hip") and m.geom_contype[i]
    ]
    assert hip and finger
    g = row["events"]["opening"]
    obs = np.load(p / "reference.npz")["measured"]

    def gap(i):
        d.qpos[:7] = x[i, :7]
        d.qpos[bid] = x[i, 7:]
        d.qpos[hid] = obs[i - 65]
        mj.mj_fwdPosition(m, d)
        return min(mj.mj_geomDistance(m, d, j, k, 0.10, None) for j in finger for k in hip)

    return min((round(1000 * gap(i), 2), i) for i in range(g - 10, g + 31))


if __name__ == "__main__":
    for v in [0, 0.06, 0.12, 0.15, 0.18, 0.21, 0.24]:
        print(v, inspect(DAY / "20261213_2304_humano_replay/cases/bag_episode46", v))
