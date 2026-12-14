from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external import *

r, h, k = real("trash")
t = pq.read_table(F / "trash/episode_000000.parquet")
info = read(F / "trash/info.json")
names = info["features"]["action.wbc"]["names"]
w = np.stack(t["action.wbc"].to_numpy())[:, [names.index(n) for n in HAND]]
print(HAND)
for i in [0, 500, 700, 1000, 1400, 1599]:
    print(i, "measured", k[i].round(2), "teleop", h[i].round(2), "action", w[i].round(2))
for key, cmd in [("teleop", h), ("wbc", w)]:
    for lag in [0, 3, 6]:
        print(key, lag, np.mean(abs(cmd[: len(k) - lag] - k[lag:]), 0).round(3))
m = mj.MjModel.from_xml_path(str(R))
bounds = np.array([m.joint(n).range for n in HAND])
ix = np.where((np.abs(w - h) > 1e-5).any(1))[0]
print(
    "changed",
    len(ix),
    ix[[0, -1]],
    "limits",
    np.max(np.maximum(w - bounds[:, 1], bounds[:, 0] - w)),
)
print("edges", np.where(np.diff((abs(w[:, 3]) > 0.4).astype(int)))[0])
