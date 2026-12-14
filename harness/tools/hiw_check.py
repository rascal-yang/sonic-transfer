import sys, os

sys.path.insert(0, os.getcwd())
from external import *

z = np.load(A / "hiw.npz")
s = z["state"]
o = z["odom"]
print(s.shape, o.shape, s[0, 0], o[0], o[-1])
j = s[:, 1:30]
ori = rot(s[:, 30:])
m = mj.MjModel.from_xml_path(str(R))
f = feet(m, j, ori.as_euler("xyz"))
odom = np.stack([np.interp(s[:, 0], o[:, 0], v) for v in o[:, 1:].T], -1)
obs = rot(odom[:, 3:])
dy = (obs * ori.inv()).as_euler("xyz")
for i in np.linspace(0, len(s) - 1, 11).astype(int):
    print(
        round((s[i, 0] - s[0, 0]) / 1e9, 1),
        np.r_[
            f[i, :2], odom[i, :2], ori[i].as_euler("xyz")[2], obs[i].as_euler("xyz")[2], dy[i]
        ].round(3),
    )
a = f[:, :2] - f[0, :2]
b = odom[:, :2] - odom[0, :2]
for angle in [
    0,
    np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b)),
    dy[0, 2],
]:
    print(
        angle,
        np.percentile(
            norm(a @ Rotation.from_euler("z", angle).as_matrix()[:2, :2].T - b), [50, 90, 100]
        ),
    )
