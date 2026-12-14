"""Read-only end-of-grasp measurements, independently linked to a certified trace."""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from contact_review import relative, template
from sonic_transfer.common import read, require, sha, digest
from sonic_transfer.source import model


def review(p):
    case = p.parent
    root = case.parents[1]
    for k, v in read(root / "contract.sha256").items():
        require(sha(root / k) == v, "contract")
    manifest = read(root / "hashes.json")
    for f in (case / "profile.json", case / "scene.xml"):
        require(sha(f) == manifest[str(f)], "asset drift")
    row = read(case / "profile.json")
    zpath = row["grail_data"]
    require(sha(zpath) == manifest[zpath], "reference drift")
    d = read(p / "replay.json")
    require(d["certified"] and d["accepted"] and all(d["matched"].values()), "certificate")
    with np.load(p / "frames.npz") as frames:
        x = frames["qpos"]
    require(len(x) == row["ticks"] + 1 and digest(x) == d["trace_sha"], "trace drift")
    m = model(case)
    with np.load(zpath) as z:
        ref = relative(m, template(m, z, len(z["obj"]) - 1))[0]
    centers = np.stack([relative(m, q)[0] for q in x[-26:]])
    e = float(np.linalg.norm(centers[-1] - ref))
    require(abs(e - d["grip_review"]["events"][-1]["center_error_m"]) < 1e-8, "wrist center error")
    return dict(
        integration=d["integration_sha"],
        last_0_5s_object_dz_m=float(x[-1, -5] - x[-26, -5]),
        last_0_5s_wrist_relative_motion_m=float(np.linalg.norm(centers[0] - centers[-1])),
        terminal_wrist_relative_error_m=e,
        last_1s_max_axis_error_rad=d["axis_error_rad"]["maximum"],
        last_1s_opposed_ticks=d["final_opposed"],
        peak_grip_N=d["metrics"]["grip_peak"],
        end_lift_m=d["end"],
        start_y_m=row.get("start_y", 0),
        closure_gain=row["closure_gain"],
    )


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]))))
