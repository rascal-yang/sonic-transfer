"""Score right-hand single-closure references by nominal elbow room during lift. Zero physics."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco as mj
from adapters import dojo, world, landmarks, F
from sonic_transfer.common import BODY, R, indices, norm, read, require, sha, save, now


def screen(ep, m):
    src, _, r, h, k = dojo("R02", ep)
    close = norm(h[:, 7:]) > 1.5
    events = np.flatnonzero(close[1:] & ~close[:-1]) + 1
    base = dict(episode=ep, sha256=sha(src), length=len(r))
    if (
        len(events) != 1
        or events[0] <= 40
        or not close[events[0] :].all()
        or events[0] + 50 >= len(r)
    ):
        return dict(**base, eligible=False, events=events)
    t = int(events[0])
    pose = world(r, [8.55, 1.9], 0)
    p = landmarks(m, pose, k)
    grip = (p[:, 1, 1:3].mean(1) + p[:, 1, 3]) * 0.5
    start = np.median(grip[t - 4 : t + 10], axis=0)
    d = mj.MjData(m)
    addr = indices(m, BODY)
    gap = []
    for i in range(t, len(r)):
        if grip[i, 2] - start[2] < 0.04:
            continue
        d.qpos[:7] = pose[i, :7]
        d.qpos[addr] = pose[i, 7:]
        mj.mj_kinematics(m, d)
        # Nominal upright basket under center grasp. Diagnostic only, no simulator steps.
        point = d.body("right_elbow_link").xpos - grip[i] + [0, 0, 0.195]
        gap.append(np.max(abs(point) - [0.24, 0.167, 0.075]))
    return dict(
        **base,
        eligible=True,
        closure=t,
        grip=start,
        elbow_gap_p10=np.percentile(gap, 10) if gap else None,
        lift=np.median(grip[-50:, 2]) - start[2],
        peak_lateral_speed=np.max(norm(np.diff(grip[t:, :2], axis=0))) * 50,
        left_finger_x=np.max(p[:t, 0, 1:3, 0]),
        final=grip[-50:].mean(0),
    )


def main():
    start = now()
    m = mj.MjModel.from_xml_path(str(R))
    paths = sorted((F / "dojo/R02").glob("episode_*.parquet"))
    rows = [screen(int(p.stem.split("_")[-1]), m) for p in paths]
    save(
        Path(__file__).resolve().parents[1] / "retail_screen.json",
        dict(start=start, end=now(), physics_steps=0, rows=rows),
    )
    for r in sorted(
        (r for r in rows if r.get("elbow_gap_p10") is not None), key=lambda r: -r["elbow_gap_p10"]
    ):
        print(
            r["episode"],
            r["length"],
            round(r["elbow_gap_p10"], 3),
            round(r["lift"], 2),
            r["grip"].round(2),
            r["final"].round(2),
            round(r["left_finger_x"], 2),
        )


if __name__ == "__main__":
    main()
