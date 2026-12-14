"""Kinematic audit of Dojo factory trajectories and estimated reset."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters import dojo, landmarks, mj, R, np, yaw, world

m = mj.MjModel.from_xml_path(str(R))
for i in map(int, sys.argv[1:]):
    f, desc, r, h, k = dojo("I04", i)
    p = landmarks(m, r, k)
    hands = p[:, :, 1:].mean(2)
    s = hands[:, 1]
    inds = np.flatnonzero((np.abs(s[:, 2] - 1) < 0.08) & (s[:, 0] > 0.35))
    print(
        i,
        len(r),
        "goal",
        np.round(r[-1, :2], 3),
        "hand window",
        len(inds),
        inds[0] if len(inds) else None,
        inds[-1] if len(inds) else None,
        "end yaw",
        np.round(yaw(r[-1, 3:7]), 3),
    )
    if len(inds):
        for j in np.linspace(0, len(inds) - 1, 6).astype(int):
            t = inds[j]
            print(t, np.round(np.r_[s[t], p[t, 1, 0], r[t, :2]], 3))
