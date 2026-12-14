"""Reconstruct SIMPLE MP joint references and scene. No dynamics integration."""

import json
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from humano.mt.sonic.policy_parameters import default_angles as Q
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from .common import (
    BODY,
    CALIBRATION_TAIL,
    HAND,
    PRE,
    R,
    S,
    digest,
    indices,
    read,
    require,
    rot,
    save,
    yaw,
)


def read_mp(inputs, i):
    meta = read(inputs / "info.json")
    require(meta["fps"] == 50, "Requires SIMPLE MP 50 Hz")
    t = pq.read_table(inputs / f"episode_{i:06d}.parquet")
    require(
        (t["episode_index"].to_numpy() == i).all()
        and len(t) == read(inputs / f"{i}.json")["length"],
        "Episode mismatch",
    )

    def x(k):
        v = np.stack(t[k].to_numpy())
        require(np.isfinite(v).all(), f"Invalid {k}")
        return v

    require(len(t) > 14, "Episode too short for contact calibration")
    s = x("states")
    a = x("action")
    n = len(t)
    require(np.max(abs(x("timestamp") - np.arange(n) / 50)) < 1e-4, "Missing or shifted timestamps")
    require(a.shape == (n, 36) and s.shape == (n, 32), "Unexpected MP schema")
    order = [meta["features"]["action"]["names"].index(k) for k in HAND]
    measured = x("observation.hand_joints")
    require(
        sorted(order) == list(range(14)) and np.allclose(s[:, order], measured),
        "Hand mapping mismatch",
    )
    j = np.c_[x("observation.leg_joints"), x("observation.arm_joints")]
    require(j.shape == (n, 29) and np.allclose(j[:, 15:], s[:, 14:28]), "Body mapping mismatch")
    require(np.isin(a[:, 34], [0, 1]).all(), "MP column 34 must be a binary flag")
    return j, a[:, order], measured


def feet(m, joints, angles=None):
    d = mj.MjData(m)
    b = indices(m, BODY)
    ids = [m.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    gs = [np.where((m.geom_bodyid == i) & (m.geom_size[:, 0] == 0.005))[0] for i in ids]
    assert all(len(i) == 4 for i in gs)
    soles = []
    theta = []
    for joint in joints:
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[b] = joint
        mj.mj_kinematics(m, d)
        soles.append(
            [d.xpos[i] + m.geom_pos[g] @ d.xmat[i].reshape(3, 3).T for i, g in zip(ids, gs)]
        )
        theta.append(yaw(d.xquat[ids]))
    soles = np.array(soles)
    if angles is None:
        h = soles[:, :, :, 2].min(2)
        w = np.exp(-(h - h.min(1, keepdims=True)) / 0.012)
        w = w[:-1] * w[1:]
        delta = np.diff(np.unwrap(theta, axis=0), axis=0)
        heading = np.r_[0, -np.cumsum((w * delta).sum(1) / w.sum(1))]
        angles = np.c_[np.zeros((len(joints), 2)), heading]
    r = Rot.from_euler("xyz", angles)
    p = soles.reshape(len(joints), 8, 3) @ r.as_matrix().transpose(0, 2, 1)
    z = p[:, :, 2]
    w = np.exp(-(z - z.min(1, keepdims=True)) / 0.01)
    w = w[:-1] * w[1:]
    v = -(w[:, :, None] * np.diff(p[:, :, :2], axis=0)).sum(1) / w.sum(1)[:, None]
    return np.c_[
        np.vstack([np.zeros(2), v.cumsum(0)]),
        0.005 - z.min(1),
        np.roll(r.as_quat(), 1, axis=1),
        joints,
    ]


def reference_sample(reference, frames):
    reference = np.asarray(reference)
    f = np.clip(frames, 0, len(reference) - 1)
    if reference.ndim != 2 or reference.shape[1] != 36 or len(reference) < 2:
        raise ValueError("Planner requires >=2 36D frames")
    v = np.stack(
        [np.interp(f, np.arange(len(reference)), reference[:, j]) for j in range(36)], axis=-1
    )
    v[:, 3:7] = np.roll(
        Slerp(np.arange(len(reference)), rot(reference[:, 3:7]))(f).as_quat(), 1, axis=-1
    )
    return v


def vec(x):
    return " ".join(map(str, x))


def model(f):
    return mj.MjModel.from_xml_path(str(f / "scene.xml"))


def wrid(m):
    return m.body("right_wrist_yaw_link").id


def geometry(m, d):
    w = wrid(m)
    a = d.xmat[w].reshape(3, 3)
    return np.r_[d.xpos[w], d.xquat[w], d.xpos[w] + a @ [0.152, 0.04, 0]]


def prepare(inputs, i, f):
    start = time.monotonic()
    f.mkdir(parents=True, exist_ok=False)
    environment = json.loads(read(inputs / f"{i}.json")["environment_config"])
    layout = environment["layout"]["actors"]
    p = environment["dr_state_dict"]["spatial"]["g1_wholebody"]
    require(
        environment["uid"] == "g1_wholebody_tabletop_grasp_mp"
        and layout["target"]["asset"]["label"] == "chips_can",
        "v1 supports tabletop MP chips_can only",
    )
    j, hand, measured = read_mp(inputs, i)
    height = 0.785 - p["position"][2]
    require(abs(height - 0.785) < 1e-7, "Unsupported elevated reset")
    xml = ET.parse(R)
    xml.find("compiler").attrib.pop("meshdir")
    for e in xml.iter("mesh"):
        e.set("file", str(R.parent / "meshes" / e.get("file")))
    ET.SubElement(
        xml.getroot(),
        "option",
        timestep=".005",
        integrator="implicitfast",
        iterations="50",
        gravity="0 0 -9.81",
    )
    w = xml.findall("worldbody")[-1]
    ET.SubElement(
        w,
        "geom",
        name="floor",
        type="plane",
        size="0 0 1",
        friction="1 .005 .0001",
        rgba=".4 .48 .51 1",
    )
    for name, v in layout.items():
        pos = np.array(v["pose"]["position"], float)
        pos[2] += height
        b = ET.SubElement(w, "body", name=name, pos=vec(pos), quat=vec(v["pose"]["quaternion"]))
        if name.startswith("table"):
            ET.SubElement(
                b,
                "geom",
                name=name,
                type="box",
                size=vec(np.array(v["size"]) * 0.5),
                friction="2 .04 .0005",
                priority="10",
                condim="6",
                rgba=".66 .46 .28 1" if name == "table" else ".15 .46 .42 1",
            )
        else:
            paths = sorted(
                (
                    S / f"data/assets/graspnet/collision_models_mujoco/{int(v['uid']):03d}/split"
                ).glob("*.obj")
            )
            require(paths, f"No collision meshes for {name} under {S}")
            ET.SubElement(b, "freejoint", name=name)
            for num, path in enumerate(paths):
                key = f"{name}_{num}"
                ET.SubElement(xml.find("asset"), "mesh", name=key, file=str(path))
                ET.SubElement(
                    b,
                    "geom",
                    type="mesh",
                    mesh=key,
                    name=key,
                    mass=str(0.1 / len(paths)),
                    condim="4",
                    friction=".8 .05 .005",
                    solref=".005 2",
                    rgba=".95 .41 .08 1" if name == "target" else ".32 .52 .66 1",
                )
    xml.write(f / "scene.xml")
    m = model(f)
    d = mj.MjData(m)
    require(
        m.joint("target").qposadr[0] == 50
        and m.joint("target").dofadr[0] == 49
        and abs(m.opt.timestep - 0.005) < 1e-12,
        "Unexpected target or physics layout",
    )
    d.qpos[:2] = p["position"][:2]
    d.qpos[3:7] = p["quaternion"]
    d.qpos[indices(m, BODY)] = Q
    d.qpos[indices(m, BODY)[15:]] = j[0, 15:]
    d.qpos[indices(m, BODY)[[15, 16, 22, 23]]] += [-0.36, 0.15, -0.36, -0.15]
    mj.mj_forward(m, d)
    foot = [
        g
        for g in range(m.ngeom)
        if "ankle_roll" in m.body(m.geom_bodyid[g]).name and m.geom_size[g, 0] == 0.005
    ]
    assert len(foot) == 8
    d.qpos[2] += 0.006 - min(d.geom_xpos[foot, 2])
    mj.mj_forward(m, d)
    q = d.qpos.copy()
    contacts = [([m.body(m.geom_bodyid[k]).name for k in c.geom], c.dist) for c in d.contact]
    assert all(
        m.body_rootid[m.geom_bodyid[k]] != m.body("pelvis").id for c in d.contact for k in c.geom
    ), contacts
    r = feet(m, j)
    r[:, :3] = rot(p["quaternion"]).apply(r[:, :3])
    r[:, :2] += p["position"][:2]
    r[:, 3:7] = np.roll((rot(p["quaternion"]) * rot(r[:, 3:7])).as_quat(), 1, axis=1)
    ws = []
    b = indices(m, BODY)
    for x in r:
        d.qpos[:7] = x[:7]
        d.qpos[b] = x[7:]
        mj.mj_kinematics(m, d)
        ws.append(geometry(m, d))
    ws = np.stack(ws)
    n = len(j)
    cl = int(np.argmax(np.linalg.norm(hand[:, 7:], axis=1) > 2.45))
    require(0 < cl and cl + 14 < n, "Missing or late closure")
    raw = r.copy()
    r[:, 7:] = gaussian_filter1d(r[:, 7:], 1.6, axis=0)
    pre = reference_sample(
        np.stack([np.r_[q[:7], q[b]], r[0]]),
        0.5 - 0.5 * np.cos(np.pi * np.clip((np.arange(PRE) - 25) / 40, 0, 1)),
    )
    body = np.vstack([pre, r, np.tile(r[-1], (CALIBRATION_TAIL + 1, 1))])
    hands = np.vstack([np.tile(hand[0], (PRE, 1)), hand, np.tile(hand[-1], (CALIBRATION_TAIL, 1))])
    np.savez_compressed(
        f / "input.npz",
        initial=q,
        body=body,
        hands=hands,
        source=raw,
        source_hand=measured,
        wrists=ws,
    )
    s = dict(
        ep=i,
        task=environment["uid"],
        name=layout["target"]["asset"]["label"],
        n=n,
        close=cl,
        frame_shift=PRE,
        tail=CALIBRATION_TAIL,
        initial=q,
        initial_contacts=contacts,
        table_z=height,
        first_center=q[50:53],
        wrist_at_close=ws[cl],
        finger_sha=digest(hands),
        initial_sha=digest(q),
        body_sha=digest(body),
        hand_dtype=str(hand.dtype),
        source_plan_s=time.monotonic() - start,
        source_root="foot odometry + source reset, pelvis roll and pitch assumed zero",
    )
    save(f / "source.json", s)
    return s
