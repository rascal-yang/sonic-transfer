"""Build the new task references. All paths in original evidence stay read-only."""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from humano.mt.sonic.policy_parameters import default_angles as Q
from scipy.ndimage import gaussian_filter1d as smooth

from sonic_transfer.common import BODY, HAND, ROOT, H, R, S, indices, read, require, rot, sha
from sonic_transfer.planning import ramp
from sonic_transfer.source import feet, reference_sample, vec

HERE = Path(__file__).resolve().parent
DAY = ROOT / "experiments/2026-12/13"
E = DAY / "20261213_1158_external_sonic10_transfer"
T = ROOT / "exports/humano_spatial_v2.2/train/spatial/G1WholebodyTableApplePickTeleop"
X = E / "adapters"
LID = "crapper_cd6fa77f725b7ec4a4ced5913731ae93_1_2_0"
HINGE = LID + "_joint_0"


def scene(out, layout):
    xml = ET.parse(R)
    xml.find("compiler").attrib.pop("meshdir")
    xml.find("compiler").set("balanceinertia", "true")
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
        rgba=".42 .47 .49 1",
    )
    for name, v in layout.items():
        pos = v["pose"]["position"]
        quat = v["pose"]["quaternion"]
        if name == "articulated":
            idx = int(v["uid"])
            p = H / f"data/assets/articulated/{idx:03}/output_mjcf/{idx:03}.xml"
            asset = ET.parse(p)
            for elem in asset.find("asset"):
                if elem.get("file"):
                    elem.set("file", str(p.parent / elem.get("file")))
                xml.find("asset").append(elem)
            if idx == 0:
                df = asset.find("default")
                df.set("class", "chair")
                ET.SubElement(xml.getroot(), "default").append(df)
                asset.find("worldbody/body").set("childclass", "chair")
                for joint in asset.iter("joint"):
                    if joint.get("type") == "hinge" and joint.get("range"):
                        joint.set(
                            "range", vec(np.deg2rad(np.fromstring(joint.get("range"), sep=" ")))
                        )
            else:
                xml.getroot().append(asset.find("default"))
            if asset.find("contact") is not None:
                xml.getroot().append(asset.find("contact"))
            frame = ET.SubElement(w, "frame", pos=vec(pos), quat=vec(quat))
            for elem in asset.find("worldbody"):
                frame.append(elem)
            continue
        b = ET.SubElement(w, "body", name=name, pos=vec(pos), quat=vec(quat))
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
                rgba=".66 .46 .28 1",
            )
        else:
            paths = sorted(
                (
                    S / f"data/assets/graspnet/collision_models_mujoco/{int(v['uid']):03d}/split"
                ).glob("*.obj")
            )
            require(paths, name)
            ET.SubElement(b, "freejoint", name=name)
            for j, path in enumerate(paths):
                key = f"{name}_{j}"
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
                    rgba=".39 .51 .66 1",
                )
    xml.write(out / "scene.xml")
    return mj.MjModel.from_xml_path(str(out / "scene.xml"))


def initial(m, xy, quat):
    d = mj.MjData(m)
    d.qpos[:2] = xy
    d.qpos[2] = 0.80
    d.qpos[3:7] = quat
    d.qpos[indices(m, BODY)] = Q
    mj.mj_forward(m, d)
    foot = [
        i
        for i in range(m.ngeom)
        if m.geom_size[i, 0] == 0.005 and "ankle_roll" in m.body(m.geom_bodyid[i]).name
    ]
    require(len(foot) == 8, "foot model")
    d.qpos[2] += 0.001 - min(d.geom_xpos[i, 2] - 0.005 for i in foot)
    return d.qpos.copy()


def padded(q, r, h):
    pre = reference_sample(np.stack([np.r_[q[:7], Q], r[0]]), ramp(np.arange(65), 25, 65))
    return np.vstack([pre, r, np.tile(r[-1], (35, 1))]), np.vstack(
        [np.tile(h[0], (65, 1)), h, np.tile(h[-1], (35, 1))]
    )


def teleop(out, i):
    src = HERE / "inputs/teleop"
    row = read(src / f"{i}.json")
    env = json.loads(row["environment_config"])
    layout = env["layout"]["actors"]
    v = layout["articulated"]
    m = scene(out, layout)
    p = env["dr_state_dict"]["spatial"]["g1_sonic"]
    q = initial(m, p["position"][:2], p["quaternion"])
    for key, value in (v["asset"]["articulate_init_joint_qpos"] or {}).items():
        q[m.joint(key).qposadr[0]] = value
    raw = src / f"episode_{i:06}.parquet"
    t = pq.read_table(raw)

    def x(k):
        return np.stack(t[k].to_numpy())

    order = [read(src / "info.json")["features"]["action"]["names"].index(k) for k in HAND]
    a = x("action")
    states = x("states")
    hand = a[:, order]
    require(
        len(t) == row["length"]
        and np.allclose(x("timestamp"), np.arange(len(t)) / 50)
        and (x("episode_index") == i).all(),
        "timing",
    )
    j = np.c_[x("observation.leg_joints"), x("observation.arm_joints")]
    require(
        np.allclose(j[:, 15:], states[:, 14:28])
        and np.allclose(j[:, [13, 14, 12]], states[:, 28:31])
        and np.allclose(states[:, order], x("observation.hand_joints")),
        "joint order",
    )
    yaw = np.r_[0, np.cumsum(a[:-1, 34]) * 0.02]
    r = feet(m, j, np.c_[np.zeros((len(j), 2)), yaw])
    r[:, :3] = rot(q[3:7]).apply(r[:, :3])
    r[:, :2] += q[:2]
    r[:, 3:7] = np.roll((rot(q[3:7]) * rot(r[:, 3:7])).as_quat(), 1, 1)
    r[:, 7:] = smooth(r[:, 7:], 1.6, axis=0)
    body, h = padded(q, np.vstack([r, r[-1]]), hand)
    key = v["asset"]["label"]
    return (
        dict(
            source="SIMPLE-Teleop",
            task=key,
            instruction=row["instruction"]["task"],
            raw=str(raw),
            episode=i,
            revision=(src / "sha.txt").read_text().strip(),
            asset=v["uid"],
        ),
        q,
        body,
        h,
    )


def cycle(out, lane):
    src = E / "inputs/IThorBathroomCloseThenOpenToiletLid_scene401" / lane
    raw = src / "episode_000000.parquet"
    cols = [
        "observation.state",
        "observation.root_orientation",
        "observation.projected_gravity",
        "timestamp",
    ] + (
        ["action.hands"]
        if lane != "sonic"
        else ["teleop.left_hand_joints", "teleop.right_hand_joints"]
    )
    t = pq.read_table(raw, columns=cols)

    def x(k):
        return np.stack(t[k].to_numpy())

    require(np.allclose(x("timestamp"), np.arange(len(t)) / 50), "time")
    j = x(cols[0])[:, np.r_[0:22, 29:36]]
    o = x(cols[1])
    o = o / np.linalg.norm(o, axis=1)[:, None]
    require(np.max(abs(rot(o).inv().apply([0, 0, -1]) - x(cols[2]))) < 1e-4, "orientation")
    h = x("action.hands") if lane != "sonic" else np.c_[x(cols[-2]), x(cols[-1])]
    shutil.copyfile(E / "target.xml", out / "scene.xml")
    m = mj.MjModel.from_xml_path(str(out / "scene.xml"))
    q = initial(m, [0.063, 2.56], [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    q[m.joint(HINGE).qposadr[0]] = -1.51844
    r = np.c_[np.tile(q[:3], (len(t), 1)), o, j]
    r = np.vstack([r, r[-1]])
    r[:, 7:] = smooth(r[:, 7:], 1.6, axis=0)
    body, h = padded(q, r, h)
    return (
        dict(
            source="LocoManiLab",
            lane=lane,
            task="cycle",
            instruction="close the toilet lid, then open it",
            raw=str(raw),
            episode=0,
            revision="c046046d93583255fdd4643cb094f76434e4ae2f",
        ),
        q,
        body,
        h,
    )


def openhlm(out):
    m = scene(out, {})
    q = initial(m, [0, 0], [1, 0, 0, 0])
    raw = X / "OpenHLM_reference.npz"
    z = np.load(raw)
    require(sha(raw) == read(X / "OpenHLM_reference.json")["output_sha"], "OpenHLM import")
    # No instrumented Dex3 pose or calibrated scene: evaluate body motion only.
    r = z["body"]
    h = np.zeros((len(r) - 1, 14), dtype=np.float32)
    body, h = padded(q, r, h)
    return (
        dict(
            source="OpenHLM",
            task="body",
            instruction="track full-body movement on flat ground",
            raw=str(raw),
            episode=0,
            revision=read(X / "OpenHLM_reference.json")["revision"],
        ),
        q,
        body,
        h,
    )


def from_accepted(out, origin, index):
    if origin == E:
        path = origin / "cases" / index[0] / index[1]
        task = index[0].split("_")[0]
        scene_file = E / "target.xml"
        key = "reference"
        name = "LocoManiLab"
        episode = 0
        instruction = "approach the toilet" if task == "walk" else "open the toilet lid"
    else:
        root = origin / "cases" / str(index)
        path = root / read(root / "done.json")["selected"]
        task = "can"
        scene_file = root / "scene.xml"
        key = "body"
        name = "SIMPLE-MP"
        episode = index
        instruction = "pick up and hold the chips can with the right hand"
    require(read(path / "replay.json")["certified"], "historical certification")
    shutil.copyfile(scene_file, out / "scene.xml")
    z = np.load(path / "commands.npz")
    body = np.load(path / "evidence.npz")[key]
    return (
        dict(
            source=name,
            task=task,
            instruction=instruction,
            raw=str(path / "commands.npz"),
            episode=episode,
            parent=str(path),
        ),
        z["initial"],
        body,
        z["hands"],
    )
