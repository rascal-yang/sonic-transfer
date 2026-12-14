"""BitRobot calibrated stereo intake. Retain explicit proxy status for unmeasured dynamics."""

from pathlib import Path
import numpy as np
import mujoco as mj
from xml.etree import ElementTree as ET
from adapters import A, F, HERE, prepare
from sources import scene, initial, padded
from sonic_transfer.common import HAND, BODY, R, indices, read, require, sha, yaw, norm, save
from sonic_transfer.source import model, vec
from tools.hiw_pose import reference

ROOT = A / "real/Picking-Trash-To-Rubbish-Bin/episode_2026-04-21_12-42-59/episode_0011"


def measured():
    root = ROOT
    meta = read(root / "lineage.json")
    g = read(root / "measurement.json")
    require(
        read(F / "HIW-500.json")["sha"] == meta["revision"]
        and meta["source"] == str(root.relative_to(A / "real")),
        "release",
    )
    files = {**meta["sha256"], **g["frames"], "channels.json": g["source"]}
    require(
        g["source"] == meta["channels_sha"] and all(sha(root / k) == v for k, v in files.items()),
        "channel/measurement drift",
    )
    t, r, od, left, right = reference(root)
    require(
        np.allclose(np.diff(t), 0.02)
        and len(t) == 923
        and np.ptp(right) < 0.005
        and np.max(norm(r[:, :2] - od[:, :2])) < 0.13,
        "odometry/hand synchronization",
    )
    r[:, :2] = od[:, :2]
    require(
        np.ptp(g["table_patches"]) < 0.01
        and np.linalg.norm(np.diff([z["estimated"] for z in g["rims"]], axis=0)) < 0.04,
        "stereo view mismatch",
    )
    # Map two observed open plateaus and one closed plateau. A partial Dex1 re-open must let go on Dex3.
    opened, closed, released = [
        float(np.median(left[(t >= a) & (t < b)])) for a, b in [(0, 2), (4, 12), (14, 18)]
    ]
    require(opened > released > closed + 0.7, "aperture")
    phase = np.clip(
        (np.where(t < 8, opened, released) - left) / (np.where(t < 8, opened, released) - closed),
        0,
        1,
    )
    edges = np.where(np.diff((phase > 0.5).astype(int)))[0] + 1
    require(len(edges) == 2 and 2.4 < t[edges[0]] < 3.5 and 12 < t[edges[1]] < 14, "transitions")
    return (
        t,
        r,
        phase,
        edges,
        [opened, closed, released],
        g,
        meta,
        [root / k for k in files] + [root / "lineage.json", root / "measurement.json"],
    )


def build(out, gain, approach="default"):
    stride = float(approach[5:]) / 100 if approach.startswith("swing") else None
    route = float(approach[5:]) / 100 if approach.startswith("route") else None
    retreat = approach == "withdraw"
    step = int(approach[4:]) / 1000 if approach.startswith("step") else None
    mobile_gain = int(approach[6:]) / 100 if approach.startswith("mobile") else None
    ratio = int(approach[5:]) / 100 if approach.startswith("blend") else None
    full = approach.startswith("full")
    if full:
        mobile_gain = int(approach[4:]) / 100
    bend = int(approach[4:]) / 100 if approach.startswith("bend") else None
    avoid = int(approach[5:]) / 100 if approach.startswith("avoid") else None
    if avoid:
        bend = 0.18
    if bend:
        mobile_gain = 1.75
        full = True
    if ratio:
        mobile_gain = 1.15
    if stride or route or retreat or step or mobile_gain:
        approach = "lift"
    t, r, phase, edges, cal, g, meta, files = measured()
    scene(out, {})
    xml = ET.parse(out / "scene.xml")
    w = xml.findall("worldbody")[-1]

    def box(body, xy, z, half, angle=0):
        ET.SubElement(
            body,
            "geom",
            type="box",
            pos=vec(np.r_[xy, z]),
            size=vec(half),
            quat=vec([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]),
            friction="1 .005 .0001",
            rgba=".42 .51 .56 1",
        )

    table = g["table_z"]
    a = -0.18
    corner = np.array([0.33, 0.34])
    center = corner + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ [0.30, -0.60]
    box(ET.SubElement(w, "body", name="table"), center, table - 0.02, [0.30, 0.60, 0.02], a)
    radius, z = g["bin_radius"], g["height"]
    b = ET.SubElement(w, "body", name="bin", pos=vec(np.r_[g["bin_xy"], 0.0]))
    ET.SubElement(
        b,
        "geom",
        type="cylinder",
        size=vec([radius + 0.012, 0.01]),
        pos="0 0 .01",
        rgba=".17 .25 .29 1",
    )
    for angle in np.arange(24) * np.pi / 12:
        box(
            b,
            (radius + 0.006) * np.array([np.cos(angle), np.sin(angle)]),
            z / 2,
            [0.006, (radius + 0.012) * np.tan(np.pi / 24), z / 2],
            angle,
        )
    pos = np.array([0.51, 0.23, table + 0.0752])
    obj = ET.SubElement(w, "body", name="payload", pos=vec(pos))
    ET.SubElement(obj, "freejoint", name="payload_free")
    for rad, h, dz, mass in [(0.029, 0.052, -0.023, 0.041), (0.016, 0.023, 0.052, 0.009)]:
        ET.SubElement(
            obj,
            "geom",
            type="cylinder",
            size=vec([rad, h]),
            pos=vec([0, 0, dz]),
            mass=str(mass),
            friction=".8 .05 .005",
            condim="4",
            rgba=".17 .63 .91 1",
        )
    xml.write(out / "scene.xml")
    m = model(out)
    heading = yaw(r[0, 3:7])
    q = initial(m, r[0, :2], [np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    hands = np.zeros((len(r), 14))
    hands[:, :7] = phase[:, None] * np.array([0, 0.7, 0.7, -1, -1.5, -1, -1.5]) * gain
    bounds = np.array([m.joint(n).range for n in HAND])
    require(np.all(hands >= bounds[:, 0]) and np.all(hands <= bounds[:, 1]), "Dex3 limits")
    ref, hands = prepare(out, r, hands, np.empty((0, 14)), {})
    body, hands = padded(q, ref, hands)
    if approach in ("clear", "lift"):
        mid = body[0].copy()
        mid[[22, 29]] = 0.94
        mid[[25, 32]] = -1.03
        mid[[23, 30]] = [0.37, -0.37]
        stage = mid.copy()
        stage[[25, 32]] = 0.36
        stage[[23, 30]] = [0.75, -0.75]
        for i in range(65):
            a, b, c = (
                (body[0], stage, i / 14)
                if i < 14
                else (stage, mid, (i - 14) / 18)
                if i < 32
                else (mid, body[65], (i - 32) / 33)
            )
            body[i, 22:] = a[22:] + (b[22:] - a[22:]) * c * c * (3 - 2 * c)
    row = dict(
        approach=approach,
        source="HIW-500",
        task="bin",
        episode=11,
        source_key=meta["source"],
        lane="hiw_stereo",
        proxy=True,
        raw=str(ROOT / "episode_0011.mcap"),
        revision=meta["revision"],
        inputs=list(map(str, files)),
        instruction="Pick up the bottle from the table, carry it to the trash bin and release it inside.",
        reference="BitRobot HIW-500 scene 8. Measured G1 29-joint q, IMU, odometry XY and foot Z. Dex1 to left Dex3 via measured aperture. No Dex3 ground truth. Two-view stereo estimates with fitted extrinsic. Bottle inertial model, table extent, bin and placement approximate. No human or background objects.",
        target="payload",
        side=0,
        object_start=pos,
        bin_xy=g["bin_xy"],
        bin_radius=radius,
        bin_height=z,
        closure=int(edges[0]),
        release=int(edges[1]),
        source_seconds=t[edges],
        aperture_calibration=cal,
        closure_gain=gain,
        hand_interface="two open plateaus / measured Dex1 closed plateau to left Dex3 wrap",
        prediction="Source-aligned wrap at the measured plateau can sustain a pickup and release in the reconstructed bin. Inspect posture vs fingertip clearance and grip peak.",
        assumptions=g["uncertainty"],
    )
    if approach == "clear":
        row["prediction"] = (
            "Arm-only 65 tick approach via abduct then flex will avoid the table edge (peak external <=10N) and improve source tracking; check early bottle strike."
        )
    if approach == "lift":
        from clearance import vertical, hiw_knots

        body, log = vertical(m, body, hiw_knots(len(body), 65 + edges[0], 65 + edges[1]))
        row.update(
            ik_plan=log,
            prediction="Vertical-only wrist offsets via arm IK can delay first contact until after preparation and clear the table when turning; check opposition and final base displacement.",
        )
    if mobile_gain:
        from mobile import config, targets
        from sonic_transfer.common import digest

        row.update(
            approach="mobile",
            mobile=config(mobile_gain),
            local_sha=digest(targets(m, body)),
            prediction="Online SONIC mode1 with measured root feedback will produce actual steps after grasp. Check retreat by tick 404, table contact, position at release, leg and wrist tracking.",
        )
    if ratio:
        row["mobile"]["source_leg_ratio"] = ratio
        row.update(
            approach="blend",
            prediction="Blending source legs into V2 future leg observations can reduce lower-body deformation while retaining actual stepping. Monitor retreat, path and impacts.",
        )
    if full:
        row["mobile"]["full"] = True
        row.update(
            approach="full",
            prediction="Preserving receding-horizon planner angles and root orientation but using mode0 upper joint observations should reduce arm posture error while retaining walking.",
        )
    if bend:
        row["mobile"]["bend"] = bend
        row.update(
            approach="bend",
            prediction="Add symmetric hip/knee/ankle flexion to reduce standing posture error without changing foot pitch or gait timing. Monitor trajectory, table contact and lift.",
        )
    if avoid:
        row["mobile"]["detour"] = avoid
        row.update(
            approach="avoid",
            prediction="Move the commanded base route toward -X beside the bin. Expect fewer left leg and table impacts. Check release distance and retention.",
        )
    if step:
        from step_path import paired

        body, audit = paired(m, body, step)
        row.update(
            approach="step",
            step_plan=audit,
            prediction="Rebuilding stance and swing from odometry with slower, taller steps will induce retreat before the table strike and reduce path P95 without changing the hands or original task.",
        )
    if stride:
        from clearance import swing

        body = swing(m, body, 285, 800, stride)
        row.update(
            approach="swing",
            swing_gain=stride,
            prediction="Stronger gait cycle about the low-pass leg reference increases retreat and travel toward the bin without shifting the target. Inspect upper-arm collision, fall and path P95.",
        )
    if route:
        from route import plan

        planned, audit = plan(body, 1.15)
        np.save(out / "planned_legs.npy", planned[:, 7:19])
        body[:, 7:19] += route * (planned[:, 7:19] - body[:, 7:19])
        row.update(
            approach="route",
            route_mix=route,
            route_audit=audit,
            prediction="Leg-only nominal velocity planner will improve retreat and bin alignment without large joint distortion. Original unwarped pose remains the fidelity target.",
        )
    if retreat:
        from clearance import withdraw

        body = withdraw(body, 1.0)
        limits = np.array([m.joint(n).range for n in BODY[22:]]).T
        require(
            ((body[:, 29:] >= limits[0]) & (body[:, 29:] <= limits[1])).all(),
            "withdraw joint limits",
        )
        row.update(
            approach="withdraw",
            prediction="Withdraw the unused right arm above table before lowering, avoiding interference with retreat. Reject a distorted route even on physical success.",
        )
    return row, q, body, hands


def inspect(m, row, q, body, h):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    require(not d.warning.number.any() and np.isfinite(d.qacc).all() and d.ncon == 0, "HIW reset")
    ids = indices(m, HAND)
    rec = []
    for i in [
        0,
        65,
        65 + row["closure"] - 6,
        65 + row["closure"],
        65 + row["closure"] + 14,
        65 + row["release"],
    ]:
        d.qpos[:7] = body[i, :7]
        d.qpos[indices(m, BODY)] = body[i, 7:]
        d.qpos[ids] = h[i]
        mj.mj_forward(m, d)
        hits = [
            (m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name, c.dist)
            for c in d.contact
            for a, b in [c.geom]
            if not 0 in m.geom_bodyid[c.geom]
        ]
        require(np.isfinite(d.qacc).all() and not d.warning.number.any(), "HIW FK")
        rec.append(
            dict(
                tick=i,
                hand=h[i, :7],
                wrist=d.body("left_wrist_yaw_link").xpos.copy(),
                digits=[
                    d.body("left_hand_" + k + "_link").xpos.copy()
                    for k in ["thumb_2", "index_1", "middle_1"]
                ],
                contacts=hits,
                bias_compensation=d.qfrc_bias[ids[:7] - 1] / 1.5,
                forward_dynamics_residual=balance_error(m, d),
                max_solver_iterations=int(d.solver_niter.max()),
                constraint_force_identity_error=float(
                    np.max(abs(d.qfrc_constraint - mul_constraint(m, d)))
                )
                if d.nefc
                else 0,
            )
        )
    return rec


def balance_error(m, d):
    force = np.zeros(m.nv)
    mj.mj_mulM(m, d, force, d.qacc)
    return float(np.max(abs(force - d.qfrc_smooth - d.qfrc_constraint)))


def mul_constraint(m, d):
    tau = np.zeros(m.nv)
    mj.mj_mulJacTVec(m, d, tau, d.efc_force)
    return tau


def review(m, row, x, h, sides):
    digit = np.asarray(sides)[:, 2:5].reshape(-1, 4, 3).max(1)
    d = mj.MjData(m)
    ids = indices(m, HAND)[:7]
    events = []
    k = row["closure"] + 65
    j = row["release"] + 65
    for i in sorted(
        set([65, k - 30, k - 10, k, k + 10, k + 35, k + 65, k + 105, k + 200, j - 60, j, j + 10])
    ):
        d.qpos[:] = x[i + 1]
        mj.mj_kinematics(m, d)
        w = d.body("left_wrist_yaw_link")
        pts = np.stack(
            [d.body("left_hand_" + s + "_link").xpos for s in ["thumb_2", "index_1", "middle_1"]]
        )
        obj = d.body("payload").xpos
        events.append(
            dict(
                tick=i,
                root=x[i + 1, :3],
                right_wrist=d.body("right_wrist_yaw_link").xpos.copy(),
                wrist=w.xpos.copy(),
                wrist_rotation=w.xmat.copy(),
                digits=pts,
                object=obj.copy(),
                wrist_object=w.xmat.reshape(3, 3).T @ (obj - w.xpos),
                digit_N=digit[i],
                target=h[i, :7],
                observed=x[i + 1, ids],
            )
        )
    return dict(events=events, peak_digit_N=digit.max(0))
