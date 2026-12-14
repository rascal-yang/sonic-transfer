"""Check opening order and sampled contacts against an exported washer episode. No integration."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from sonic_transfer.common import digest, read, require, sha
from sonic_transfer.source import model


def opening(angle, first, hand, other):
    # angle[i] precedes command i. Contact forces in the record cover four substeps per tick.
    require(len(angle) == len(hand) + 1 and len(hand) == len(other), "timeline")
    require(np.isfinite(angle).all() and 65 <= first < len(hand), "invalid first touch")
    opened = np.flatnonzero(angle >= 0.65)
    require(len(opened) and opened[0] > first, "door opened before touch")
    cross = int(opened[0])
    tail = angle[-51:]
    require(
        abs(angle[0]) < 1e-4 and tail.min() >= 0.65 and 50 * abs(np.diff(tail)).max() <= 0.15,
        "door terminal",
    )
    delta = np.maximum(0.0, np.diff(angle[: cross + 1]))
    sampled = hand[:cross] != 0
    pre = float(np.abs(angle[: first + 1]).max())
    reasons = []
    if pre >= 1e-4:
        reasons.append("motion_before_first_hand_force")
    if not sampled.any():
        reasons.append("no_sampled_hand_contact_before_open")
    if other[:cross].any():
        reasons.append("other_body_touch_during_open")
    return dict(
        first_force_tick=first,
        first_open_state=cross,
        peak_pre_touch_rad=pre,
        sampled_hand_ticks=int(sampled.sum()),
        other_ticks=int(other[:cross].sum()),
        left_ticks=int(((hand[:cross] & 1) != 0).sum()),
        right_ticks=int(((hand[:cross] & 2) != 0).sum()),
        opening_fraction_with_sampled_hand=float(delta[sampled].sum() / delta.sum()),
        min_tail_rad=float(tail.min()),
        peak_tail_rad_s=float(50 * abs(np.diff(tail)).max()),
        warnings=reasons,
    )


def review(p, parquet):
    case = p.parent
    root = case.parents[1]
    for file, h in read(root / "contract.sha256").items():
        require(sha(root / file) == h, "contract")
    hashes = read(root / "hashes.json")
    for file in (case / "profile.json", case / "scene.xml", case / "reference.npz"):
        require(sha(file) == hashes[str(file)], "input drift")
    meta = read(case / "profile.json")
    a = read(p / "replay.json")
    require(
        meta["task"] == "washer"
        and meta["source"] == "HumanoidDojo"
        and meta["runtime_task"] == "H07"
        and a["certified"]
        and a["accepted"]
        and a["exact"]
        and all(a["matched"].values()),
        "certificate",
    )
    m = model(case)
    d = mj.MjData(m)
    tab = pq.read_table(parquet, columns=["sim.qpos", "sim.nq", "action.motion_token"])
    q = np.stack(tab["sim.qpos"].to_numpy())[:, : m.nq]
    with np.load(p / "frames.npz") as frames:
        x = frames["qpos"]
    require(
        len(q) == meta["ticks"]
        and np.all(tab["sim.nq"].to_numpy() == m.nq)
        and digest(x) == a["trace_sha"]
        and np.array_equal(q, x[:-1])
        and digest(np.stack(tab["action.motion_token"].to_numpy())) == a["token_sha"],
        "state or command mismatch",
    )
    door = m.body(meta["target"]).id
    angle = x[:, m.joint("washer_door_0_joint").qposadr[0]]
    hand = np.zeros(len(q), np.int32)
    other = np.zeros(len(q), bool)
    bodies = [m.body(int(i)).name for i in m.geom_bodyid]
    for i, state in enumerate(q):
        d.qpos[:] = state
        mj.mj_fwdPosition(m, d)
        for con in d.contact:
            if con.dist > 0:
                continue
            j, k = con.geom
            if m.geom_bodyid[k] == door:
                j, k = k, j
            if m.geom_bodyid[j] != door:
                continue
            name = bodies[k]
            if name.startswith(("left_", "right_")) and ("_hand_" in name or "wrist_yaw" in name):
                hand[i] |= 1 if name.startswith("left_") else 2
            elif name not in {"washer", "world"}:
                other[i] = True
    result = opening(angle, a["first_touch"], hand, other)
    require(
        result["min_tail_rad"] == a["min_tail"]
        and result["peak_tail_rad_s"] == a["peak_tail_speed"],
        "terminal drift",
    )
    return dict(integration=a["integration_sha"], **result)


if __name__ == "__main__":
    print(json.dumps(review(*map(Path, sys.argv[1:]))))
