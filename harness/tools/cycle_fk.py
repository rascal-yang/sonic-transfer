"""Read archived joint states, compare with references and instrument contact geometry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lid_cycle import base
from sources import LID, HINGE
from sonic_transfer.common import read, sha, require, BODY, HAND, indices, digest
from sonic_transfer.source import model
import numpy as np, mujoco as mj


def read_case(lane):
    c = base / "cases" / lane
    m = model(c)
    z = np.load(c / "input.npz")
    b = z["body"]
    h = z["hands"]
    x = np.load(c / "try00/frames.npz")["qpos"]
    a = read(c / "try00/result.json")
    require(a["trace_sha"] == digest(x), "state")
    return m, b, h, x


def inspect(lane):
    m, b, h, x = read_case(lane)
    d = mj.MjData(m)
    wrists = [m.body(k + "_wrist_yaw_link").id for k in ["left", "right"]]
    middle = m.body("right_hand_middle_1_link").id
    torso = m.body("torso_link").id
    k = indices(m, BODY)
    print(lane, "pre states")
    for t in (
        [110, 140, 160, 172, 194, 209, 236, 300, 420, 550, 620, 700]
        if lane == "sonic"
        else [
            155,
            205,
            245,
            265,
            300,
            338,
            402,
            1000,
            1250,
            1340,
            1390,
            1430,
            1464,
            1494,
            1524,
            1563,
        ]
    ):
        d.qpos[:] = x[t]
        mj.mj_fwdPosition(m, d)
        actual = d.xpos[wrists[1]].copy()
        p = np.r_[x[t, :3], d.xpos[torso], actual, d.xpos[middle], x[t, k[14]], b[t, 21]]
        d.qpos[:7] = b[t, :7]
        d.qpos[k] = b[t, 7:]
        d.qpos[indices(m, HAND)] = h[t]
        mj.mj_kinematics(m, d)
        print(t, " ".join(f"{a:.2f}" for a in np.r_[p, d.xpos[wrists[1]] - actual]))


if __name__ == "__main__":
    for lane in sys.argv[1:]:
        inspect(lane)
