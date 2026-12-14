"""Review rigid motion relative to the measured wrists, including terminal state, without stepping."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from sonic_transfer.common import digest, require, read, save
from sonic_transfer.source import model


def drift(x, r, k):
    d = x[-1] - x[-1 - k]
    return dict(
        delta_xyz_m=d.tolist(),
        norm_m=float(np.linalg.norm(d)),
        angle_deg=float(np.rad2deg((r[-1] * r[-1 - k].inv()).magnitude())),
    )


def motion(p):
    proof = read(p / "replay.json")
    require(proof["certified"] and all(proof["matched"].values()), "uncertified")
    m = model(p.parent)
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    require(digest(x) == proof["trace_sha"], "trace mismatch")
    d = mj.MjData(m)
    names = ["H_carton", "left_wrist_yaw_link", "right_wrist_yaw_link"]
    ids = [m.body(n).id for n in names]
    pts = []
    axes = []
    for q in x[-51:]:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        axes.append(d.xmat[ids].copy())
        pts.append(d.xpos[ids].copy())
    pos = np.array(pts)
    rot = [Rotation.from_matrix(t.reshape(-1, 3, 3)) for t in np.array(axes).transpose(1, 0, 2)]
    center = pos[:, 0] + rot[0].apply([0, 0, 0.14])
    out = dict(path=str(p), integration=proof["integration_sha"])
    for k in [50, 25, 10]:
        stats = dict(world=drift(center, rot[0], k))
        for j in [1, 2]:
            inv = rot[j].inv()
            stats[names[j]] = drift(inv.apply(center - pos[:, j]), inv * rot[0], k)
        out[str(k)] = stats
    return out


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    cat = read(here / "training.json")
    rows = [
        dict(**motion(Path(r["path"])), source=r["source_id"], status=r.get("reason", "training"))
        for r in cat["train"] + cat["excluded"]
        if r["task"] == "carton"
    ]
    save(here / "carton_motion.json", rows)
    for r in rows:
        print(
            r["source"],
            r["status"],
            {
                k: [(round(s["norm_m"] * 1000, 1), round(s["angle_deg"], 2)) for s in r[k].values()]
                for k in ("50", "25", "10")
            },
        )
