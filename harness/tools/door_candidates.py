"""Rank source I04 by closure consistency with a verified F07 traversal. FK and static reset only."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from warehouse import GRIP, HINGE_Y, build_scene, dojo, stance, landmarks, world, HERE
from sonic_transfer.common import require, sha, read, save, now, ROOT
import tempfile
from adapters import initial, mj
from sonic_transfer.simulation import robot_overlap

OLD = ROOT / "experiments/2026-12/14/20261214_0234_humano_replay/cases/dojo_I04-0-reset"
OUT = HERE / "warehouse_candidates.json"


def cue(h, k):
    active = (h[:, [10, 12]].mean(1) > 0.5) & (k[:, [10, 12]].mean(1) > 0.4)
    at = np.flatnonzero(active)
    if not len(at):
        return None
    groups = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)
    return max(groups, key=len)


def describe(ep, m):
    f, task, r, h, k = dojo("I04", ep)
    ticks = cue(h, k)
    data = dict(episode=ep, raw_sha=sha(f), frames=len(r), eligible=False)
    if ticks is None or len(ticks) < 2:
        return data
    xy, yaw, a = stance(m, r, k)
    q = initial(m, xy, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    if robot_overlap(m, d):
        data["error"] = "initial overlap"
        return data
    p = world(r, xy, yaw)
    points = landmarks(m, p, k)[:, 1, 1:3].mean(1)
    start = int(ticks[0])
    if start < 20 or start + 25 >= len(p):
        return data
    tip = np.median(points[start : start + 20], axis=0)
    offset = GRIP[:2] - tip[:2]
    end = p[-1, :2] + offset
    path = p[:, :2] + offset
    crossing = path[abs(path[:, 1] - HINGE_Y) < 0.15]
    approach = np.max(points[: start - 10, 1] - tip[1])
    data.update(
        eligible=True,
        first=start,
        last=int(ticks[-1]),
        dt=start - a["source_tick"],
        angle=a["degrees"],
        tip=tip.tolist(),
        offset=offset.tolist(),
        cross=float(np.median(crossing[:, 0])) if len(crossing) else None,
        end=end.tolist(),
        approach=float(approach),
        speed=float(np.linalg.norm(path[-1] - path[-20]) * 50 / 19),
        sweep=(points[min(start + 90, len(p) - 1)] - tip).tolist(),
    )
    return data


def score(r, a):
    def delta(key):
        return np.array(r[key]) - a[key]

    return float(
        abs(delta("tip")[2]) / 0.04
        + abs(delta("offset")[1]) / 0.075
        + abs(delta("dt")) / 75
        + abs(delta("angle")) / 24
        + abs(delta("cross")) / 0.18
        + np.linalg.norm(delta("sweep")) / 0.28
        + max(0.0, r["approach"] - 0.025) / 0.08
        + max(0.0, 6.16 - r["end"][1]) / 0.15
        + r["speed"] / 0.08
    )


def main():
    start = now()
    with tempfile.TemporaryDirectory() as t:
        m, _ = build_scene(Path(t))
        rows = []
        for ep in range(50):
            try:
                rows.append(describe(ep, m))
            except ValueError as e:
                if str(e) != "hand order or lag mismatch":
                    raise
                rows.append(dict(episode=ep, eligible=False, error=str(e)))
    require(
        sha(OLD / "scene.xml") == read(OLD.parents[1] / "hashes.json")[str(OLD / "scene.xml")]
        and read(OLD / "try05/replay.json")["certified"]
        and rows[0]["raw_sha"] == read(OLD / "profile.json")["raw_sha"],
        "factory seed",
    )
    for r in rows:
        if r["eligible"] and r["cross"] is not None:
            r["distance"] = score(r, rows[0])
    save(
        OUT,
        dict(
            start=start,
            end=now(),
            physics_steps=0,
            rows=rows,
            anchor=str(OLD),
            implementation=sha(__file__),
        ),
    )
    for r in sorted((x for x in rows if "distance" in x), key=lambda v: v["distance"])[:18]:
        print(
            r["episode"],
            round(r["distance"], 2),
            r["first"],
            r["dt"],
            r["angle"],
            np.round(r["offset"], 3),
            round(r["tip"][2], 3),
            np.round(r["end"], 2),
            round(r["approach"], 2),
            round(r["speed"], 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
