import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiw_intake import *

f = Path(sys.argv[1])
m = model(f)
d = mj.MjData(m)
z = np.load(f / "input.npz")
for i in range(260, 751, 40):
    q = z["body"][i]
    d.qpos[:7] = q[:7]
    d.qpos[indices(m, BODY)] = q[7:]
    mj.mj_forward(m, d)
    rw = d.body("right_wrist_yaw_link").xpos
    print(
        i,
        q[:3].round(2),
        rw.round(2),
        "r:local",
        (rw - q[:3]).round(2),
        "tip",
        d.body("right_hand_middle_1_link").xpos.round(2),
        "legs",
        q[[7, 10, 13, 16]].round(2),
    )
