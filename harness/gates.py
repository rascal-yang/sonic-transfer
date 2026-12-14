"""Reject large deformations even if a task was completed. Units SI."""

import numpy as np
from adapters import landmarks
from sonic_transfer.common import BODY, HAND, indices, norm, stats, rot, require

DEFORMATION = {
    "joints_rad": 0.19,
    "root_rad": 0.38,
    "wrist_local_m": 0.16,
    "wrist_local_peak_m": 0.30,
    "hand_rad": 0.4,
    "path_m": 0.35,
}


def shape(m, pose, measured, x):
    n = len(pose)
    x = x[65 : 65 + n]
    require(len(x) == n, "coverage")
    actual = np.c_[x[:, :7], x[:, indices(m, BODY)]]
    h = x[:, indices(m, HAND)]

    def local(q):
        w = landmarks(m, q, h)[:, :, 0] - q[:, None, :3]
        return np.einsum("nti,nij->ntj", w, rot(q[:, 3:7]).as_matrix())

    diff = norm(local(actual) - local(pose)).max(1)
    metrics = dict(
        joints_rad=stats(np.mean((actual[:, 7:] - pose[:, 7:]) ** 2, 1) ** 0.5),
        root_rad=stats((rot(actual[:, 3:7]).inv() * rot(pose[:, 3:7])).magnitude()),
        wrist_local_m=stats(diff),
        path_m=stats(norm((actual[:, :2] - actual[0, :2]) - (pose[:, :2] - pose[0, :2]))),
    )
    if len(measured):
        metrics["hand_rad"] = stats(np.mean((h - measured) ** 2, 1) ** 0.5)
    flags = [k for k, v in metrics.items() if v["p95"] > DEFORMATION[k]]
    if diff.max() > DEFORMATION["wrist_local_peak_m"]:
        flags.append("wrist_local_peak_m")
    return metrics, flags


def interaction(m, row, a, x, force, sides):
    task = row["task"]
    if task == "marker":
        data = np.asarray(sides).reshape(-1, 4, 6)
        i = m.joint("O11_free").qposadr[0]
        z = x[:, i + 2]
        axes = rot(x[:, i + 3 : i + 7]).as_matrix()[:, 2, :]
        ids = np.where(m.geom_bodyid == m.body("O11").id)[0]
        require(len(ids) == 2, "marker geometry")
        bottom = np.min(
            [
                z
                + axes @ m.geom_pos[g]
                - abs(axes @ rot(m.geom_quat[g]).as_matrix()) @ m.geom_size[g]
                for g in ids
            ],
            axis=0,
        )
        clearance = bottom - 0.75
        contact = data[:, :, 2:5].max((1, 2)) > 0.1
        supported = data[:, :, 5].max(1) > 0.01
        hold = contact & (~supported) & (clearance >= 0.03)
        a.update(
            end=clearance[-1],
            max_clearance=clearance.max(),
            held_frames=int(hold.sum()),
            hold_intervals=np.flatnonzero(np.diff(np.r_[False, hold, False]))
            .reshape(-1, 2)
            .tolist(),
            supported_tail=int(supported[-25:].sum()),
            contact_tail=int(contact[-25:].sum()),
        )
        return bool(
            abs(clearance[0]) < 0.003
            and supported[:65].any()
            and 65 <= a["first_touch"] <= np.argmax(hold)
            and hold[-25:].all()
            and a["end_speed"] <= 0.25
        )
    if task == "washer":
        angle = x[:, m.joint("washer_door_0_joint").qposadr[0]]
        tail = angle[-51:]
        touch = force[:, 0].reshape(-1, 4).max(1) > 0.1
        v = np.abs(np.diff(tail)) * 50
        a.update(end=angle[-1], max_angle=angle.max(), min_tail=tail.min(), peak_tail_speed=v.max())
        return bool(
            abs(angle[0]) < 1e-4
            and touch.sum() >= 2
            and 65 <= touch.argmax() <= np.argmax(angle >= 0.65)
            and tail.min() >= 0.65
            and v.max() <= 0.15
            and a["end_speed"] <= 0.25
        )
    if task == "carton":
        i = m.joint("H_carton_free").qposadr[0]
        rotm = rot(x[:, i + 3 : i + 7]).as_matrix()
        clearance = (
            x[:, i + 2]
            + 0.14 * rotm[:, 2, 2]
            - np.abs(rotm[:, 2, :]) @ np.array([0.21, 0.15, 0.14])
            - 0.76
        )
        both = np.asarray(sides)[:, :2].reshape(-1, 4, 2).max(1).min(1) > 0.1
        a.update(
            end=clearance[-1],
            min_tail=clearance[-50:].min(),
            max_clearance=clearance.max(),
            both_tail=int(both[-50:].sum()),
        )
        return bool(
            clearance[0] < 0.005
            and clearance[-50:].min() >= 0.05
            and both[-50:].sum() >= 45
            and both[-1]
            and a["first_touch"] >= 65
            and np.ptp(clearance[-50:]) < 0.05
            and a["end_speed"] <= 0.25
        )
    if task in ("bottle", "bin"):
        i = m.joint("payload_free").qposadr[0]
        obj = x[:, i : i + 3]
        data = np.array(sides)[:, :5].reshape(-1, 4, 5)
        grasp = data[:, :, 2:] > 0.1
        opposed = (grasp[:, :, 0] & grasp[:, :, 1:].any(2)).any(1)
        contact = data[:, :, row["side"]].max(1) > 0.1
        lift = obj[:, 2] - row["object_start"][2]
        held = opposed & (lift > 0.045)
        onset = np.argmax(lift > 0.045)
        a.update(
            end=lift[-1],
            max_lift=lift.max(),
            opposed_frames=int(opposed.sum()),
            held_frames=int(held.sum()),
            contact_by_digit=(grasp.any(1)).sum(0),
            final_object=obj[-1],
        )
        if not (
            a["first_touch"] >= 65
            and contact.any()
            and contact.argmax() <= onset
            and held.sum() >= 15
            and a["end_speed"] <= 0.25
        ):
            return False
        if task == "bottle":
            axes = rot(x[-50:, i + 3 : i + 7]).as_matrix()[:, :, 2]
            axis_error = np.arccos(np.clip(axes @ np.asarray(row["source_end_axis"]), -1, 1))
            dz = abs(obj[-50:, 2] - row["source_end_z"])
            a.update(
                axis_error_rad=stats(axis_error),
                height_error_m=stats(dz),
                final_opposed=int(held[-50:].sum()),
            )
            return bool(
                held[-50:].sum() >= 40
                and contact[-1]
                and lift[-50:].min() >= 0.15
                and axis_error.max() <= 0.65
                and dz.max() <= 0.15
                and np.ptp(lift[-25:]) < 0.06
            )
        dist = norm(obj[:, :2] - obj[0, :2])
        binerr = np.max(abs(obj[:, :2] - row["bin_xy"]), axis=1)
        axes = rot(x[-20:, i + 3 : i + 7]).as_matrix()[:, :, 2]
        if row["lane"] == "hiw_stereo":
            # Both cylinder envelopes must remain within the open bin for the full final window.
            c = np.array(row["bin_xy"])
            h = row["bin_height"]
            rad = row["bin_radius"]
            u = obj[-20:]
            inside = []
            for radius, half, offset in [(0.029, 0.052, -0.023), (0.016, 0.023, 0.052)]:
                center = u + axes * offset
                lateral = norm(center[:, :2] - c) + half * norm(axes[:, :2]) + radius
                dz = radius * norm(axes[:, :2]) + half * abs(axes[:, 2])
                inside.append(
                    (lateral <= rad) & (center[:, 2] + dz < h) & (center[:, 2] - dz >= 0.018)
                )
            placed = bool(np.all(inside))
            over = (
                (norm(obj[:, :2] - c) < rad)
                & (obj[:, 2] > h)
                & contact
                & (np.arange(len(x)) > onset)
            )
            carry = (dist > 0.35) & contact & (obj[:, 2] > 0.20) & (np.arange(len(x)) > onset)
            a.update(
                above_bin=int(over.sum()),
                carried=int(carry.sum()),
                bin_error_end=norm(obj[-1, :2] - c),
                contained=placed,
            )
            return bool(
                placed
                and carry.sum() >= 10
                and over.any()
                and np.argmax(carry) <= np.where(over)[0][-1]
                and not contact[-20:].any()
                and norm(obj[-20:] - obj[-1]).max() < 0.025
            )
        if row["lane"] == "hiw":
            extent = 0.032 * np.sqrt(np.maximum(0, 1 - axes**2)) + 0.059 * abs(axes)
        else:
            extent = np.maximum(0.073 + 0.044 * abs(axes), 0.021 + 0.151 * abs(axes))
        contained = (abs(obj[-20:, :2] - row["bin_xy"]) + extent[:, :2] < 0.17).all() and (
            obj[-20:, 2] + extent[:, 2] < row["bin_height"]
        ).all()
        # Carry under contact then release over the opening, settle inside and let go.
        over = (
            contact
            & (binerr < 0.15)
            & (obj[:, 2] > row["bin_height"])
            & (np.arange(len(x)) > onset)
        )
        carry = contact & (dist > 0.35) & (obj[:, 2] > 0.20) & (np.arange(len(x)) > onset)
        a.update(above_bin=int(over.sum()), carried=int(carry.sum()), bin_error_end=binerr[-1])
        return bool(
            carry.sum() >= 10
            and over.any()
            and np.argmax(carry) <= np.where(over)[0][-1]
            and contained
            and obj[-20:, 2].min() > 0.02
            and not contact[-20:].any()
            and norm(obj[-20:] - obj[-1]).max() < 0.025
        )
    raise ValueError(task)
