"""Compare calibrated source cues with geometric contact in exported proxy replays. No simulation steps."""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco as mj
import pyarrow.parquet as pq
from sonic_transfer.common import sha, digest, require, read, rot
from sonic_transfer.source import model


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def evaluate(row, q, opposition, left, other, env, axis):
    """All indices are pre-control states, including one terminal state."""
    bag = row["lane"] == "trash"
    if bag:
        close, release = (row["events"][key] for key in ("close", "release"))
    else:
        close, release = (65 + row[key] for key in ("closure", "release"))
    require(
        0 < close < release - 20
        and release + 10 < len(q)
        and len(q) == len(opposition) == len(left) == len(other) == len(env) == len(axis)
        and np.all(~opposition | left),
        "carry window",
    )
    top = q[:, 2] > row["bin_height"]
    diff = q[:, :2] - row["bin_xy"]
    over = top & (
        (abs(diff).max(1) < 0.15) if bag else (np.linalg.norm(diff, axis=1) < row["bin_radius"])
    )
    lifted = q[:, 2] - q[0, 2] > 0.045
    grip = np.flatnonzero(lifted & opposition)
    require(len(grip) > 0, "no sampled opposed lift")
    first = int(grip[0])
    require(first < release, "sampled lift after release")
    held = slice(first, release)
    end = slice(release - 19, release + 1)
    flags = []
    last = int(np.flatnonzero(opposition)[-1])
    missing = intervals(
        (~opposition) & (np.arange(len(q)) >= first) & (np.arange(len(q)) < release)
    )
    if not (release - 1 <= last <= release + 10):
        flags.append("opposition_off_cue")
    if not (over[end] & opposition[end]).all():
        flags.append("incomplete_opposition_over_bin")
    if missing:
        flags.append("intermittent_opposition")
    if other[held].any():
        flags.append("other_robot_contact")
    if env[held].any():
        flags.append("environment_contact_during_carry")
    if left[-20:].any() or other[-20:].any():
        flags.append("robot_contact_at_end")
    if bag and (axis[close:release, 2] < 0).any():
        flags.append("inverted_bag")
    return dict(
        close=close,
        release=release,
        first_opposed_lift=first,
        last_opposed=last,
        release_delta_s=(last - release) / 50,
        opposed_over_bin_final_20=int((over[end] & opposition[end]).sum()),
        carry_frames=release - first,
        carry_opposition_frames=int(opposition[held].sum()),
        carry_discontinuities=missing,
        carry_environment_ticks=int(env[held].sum()),
        carry_other_robot_ticks=int(other[held].sum()),
        max_axis_tilt_deg=float(np.degrees(np.arccos(np.clip(axis[held, 2], -1, 1))).max()),
        travel_xy_m=float(np.linalg.norm(q[release, :2] - q[first, :2])),
        terminal_span_m=float(np.linalg.norm(q[-20:] - q[-1], axis=1).max()),
        warnings=flags,
        training_allowed=False,
    )


def review(p, parquet):
    case = p.parent
    root = case.parents[1]
    for name, expected in read(root / "contract.sha256").items():
        require(sha(root / name) == expected, "contract drift")
    hashes = read(root / "hashes.json")
    for f in (case / "profile.json", case / "scene.xml"):
        require(sha(f) == hashes[str(f)], "input drift")
    row = read(case / "profile.json")
    proof = read(p / "replay.json")
    require(
        row["proxy"]
        and row["lane"] in ("trash", "hiw_stereo")
        and proof["certified"]
        and proof["exact"]
        and proof["accepted"]
        and all(proof["matched"].values()),
        "carry evidence",
    )
    m = model(case)
    with np.load(p / "frames.npz") as frames:
        x = frames["qpos"]
    q = np.stack(pq.read_table(parquet, columns=["sim.qpos"])["sim.qpos"].to_numpy())
    require(
        digest(x) == proof["trace_sha"]
        and len(x) == row["ticks"] + 1
        and np.array_equal(q[:, : m.nq], x[:-1]),
        "carry export",
    )
    idx = m.joint("payload_free").qposadr[0]
    expected = np.array(row["initial"])
    delta = np.array(read(p / "plan.json")["offset"])
    require(delta.shape == (2,), "XY reset")
    expected[idx : idx + 2] += delta
    require(np.array_equal(x[0], expected), "unexplained reset change")
    axes = rot(x[:, idx + 3 : idx + 7]).as_matrix()[:, :, 2]
    data = mj.MjData(m)
    body = m.body("payload").id
    pelvis = m.body("pelvis").id
    contacts = np.zeros((len(x), 4), bool)
    wrist = m.body("left_wrist_yaw_link").id
    center = []
    pairs = {}
    for i, pose in enumerate(x):
        data.qpos[:] = pose
        mj.mj_fwdPosition(m, data)
        center.append(data.xmat[wrist].reshape(3, 3).T @ (data.xipos[body] - data.xpos[wrist]))
        names = []
        for c in data.contact:
            if c.dist > 0:
                continue
            a, b = m.geom_bodyid[c.geom]
            if b == body:
                a, b = b, a
            if a != body:
                continue
            name = m.body(int(b)).name
            if not name.startswith("left_hand_") and name != "left_wrist_yaw_link":
                pairs.setdefault(name or "world", []).append((i, float(c.dist), int(c.exclude)))
            if m.body_rootid[b] != pelvis:
                contacts[i, 3] = True
            elif name.startswith("left_hand_") or name == "left_wrist_yaw_link":
                names.append(name)
                contacts[i, 1] = True
            else:
                contacts[i, 2] = True
        contacts[i, 0] = any("thumb" in s for s in names) and any(
            "index" in s or "middle" in s for s in names
        )
    result = evaluate(row, x[:, idx : idx + 3], *contacts.T, axes)
    start, end = result["first_opposed_lift"], result["release"]
    center = np.array(center)
    result["incidental"] = {}
    for name, values in pairs.items():
        hits = [(i, dist, exclude) for i, dist, exclude in values if start <= i < end]
        if hits:
            result["incidental"][name] = dict(
                ticks=len(set(i for i, _, _ in hits)),
                first=hits[0][0],
                last=hits[-1][0],
                depth_mm=-1000 * min(d for _, d, _ in hits),
                excluded=sum(bool(e) for _, _, e in hits),
            )
    result.update(
        integration=proof["integration_sha"],
        reset_delta_xy_m=delta.tolist(),
        wrist_relative_COM_peak_m=float(
            np.linalg.norm(center[start:end] - center[start], axis=1).max()
        ),
        source_clock="WBC opening" if row["lane"] == "trash" else "Dex1 aperture midpoint",
        evidence="50 Hz sampled geometric contact including terminal state. Not force or real object pose.",
    )
    return result


if __name__ == "__main__":
    print(json.dumps(review(*map(Path, sys.argv[1:])), allow_nan=False))
