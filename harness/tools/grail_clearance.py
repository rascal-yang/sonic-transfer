"""Estimate clearance along the preparation reference from collision geometry. Does not step."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import BODY, HAND, indices, read, ROOT
from sonic_transfer.source import model
from clearance import profile
import numpy as np
import mujoco as mj


def offsets(b, side, amount):
    j = 7 + BODY.index(side + "_shoulder_roll_joint")
    x = b.copy()
    x[:, j] += (1 if side == "left" else -1) * profile(
        len(b), [(0, 0), (24, 0), (44, amount), (65, amount), (82, 0), (len(b) - 1, 0)]
    )
    return x


def check(c):
    m = model(c)
    d = mj.MjData(m)
    with np.load(c / "input.npz") as z:
        b, h, q = z["body"], z["hands"], z["initial"]
    j = indices(m, BODY)
    fingers = indices(m, HAND)

    def geom(prefix):
        return [
            k
            for k, g in enumerate(m.geom_bodyid)
            if m.body(g).name.startswith(prefix) and (m.geom_contype[k] or m.geom_conaffinity[k])
        ]

    parts = [geom("table"), geom("right_hip")]
    tips = geom("right_hand_")
    assert all(parts) and tips
    for amount in (0, 0.08, 0.16, 0.24, 0.32):
        r = offsets(b, "right", amount)
        dist = []
        for i in range(20, 83):
            d.qpos[:] = q
            d.qpos[:7] = r[i, :7]
            d.qpos[j] = r[i, 7:]
            d.qpos[fingers] = h[i]
            mj.mj_fwdPosition(m, d)
            dist.append(
                [
                    min(
                        [0.0]
                        + [
                            v.dist
                            for v in d.contact
                            if (v.geom[0] in group and v.geom[1] in tips)
                            or (v.geom[1] in group and v.geom[0] in tips)
                        ]
                    )
                    for group in parts
                ]
            )
        print(
            c.name,
            amount,
            "right finger penetration table and hip mm",
            np.round(np.min(dist, axis=0) * 1000, 2),
            "tick",
            np.argmin(dist, axis=0) + 20,
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(Path(name))
