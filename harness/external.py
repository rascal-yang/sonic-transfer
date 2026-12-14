"""GRAIL reference motions and two real-robot sources, always output poses, never source latents."""

from pathlib import Path
import numpy as np
import mujoco as mj
import pyarrow.parquet as pq
from scipy.spatial.transform import Slerp, Rotation
from adapters import F, A, landmarks, world
from sonic_transfer.common import BODY, HAND, R, indices, read, require, norm, yaw, rot
from sonic_transfer.source import feet, reference_sample, vec


def grail(data):
    z = np.load(data)
    require(
        abs(float(z["clearance"])) < 0.0001 and z["raw_long_axis"] in (1, 2), "source table contact"
    )
    require(z["fps"] == 25 and z["hand_dof_pos"].shape[1] == 14, "GRAIL version")
    # Source articulation breadth-first, by finger link depth, L then R.
    h = z["hand_dof_pos"][:, [2, 8, 12, 0, 6, 1, 7, 5, 11, 13, 3, 9, 4, 10]]
    r = np.c_[z["root_trans_offset"], np.roll(z["root_rot"], 1, axis=1), z["dof"]]
    require(
        np.max(abs(rot(r[:, 3:7]).as_rotvec() - z["pose_aa"][:, 0])) < 1e-4, "GRAIL orientation"
    )
    ix = np.arange(len(r) * 2 - 1) / 2
    r = reference_sample(r, ix)
    h = np.array([np.interp(ix, np.arange(len(h)), v) for v in h.T]).T
    return r, h, h


def trash_path(episode):
    return F / f"trash/episode_{episode:06d}.parquet"


def real(lane, episode=0):
    m = mj.MjModel.from_xml_path(str(R))
    if lane == "trash":
        t = pq.read_table(trash_path(episode))

        def col(k):
            return np.stack(t[k].to_numpy())

        info = read(F / "trash/info.json")
        require(
            np.allclose(col("timestamp"), np.arange(len(t)) / 50)
            and np.array_equal(np.unique(col("task_index")), np.arange(5)),
            "time",
        )
        names = info["features"]["observation.state"]["names"]
        state = col("observation.state")
        j = state[:, [names.index(k) for k in BODY]]
        k = state[:, [names.index(k) for k in HAND]]
        h = (
            np.c_[col("teleop.left_hand_joints"), col("teleop.right_hand_joints")]
            .reshape(-1, 2, 7)[:, :, [0, 1, 2, 5, 6, 3, 4]]
            .reshape(-1, 14)
        )
        o = rot(col("observation.root_orientation"))
        require(
            np.max(norm(o.inv().apply([0, 0, -1]) - col("observation.projected_gravity"))) < 0.001,
            "orientation",
        )
        r = feet(m, j, o.as_euler("xyz"))
        r = world(r, np.zeros(2), -yaw(r[0, 3:7]))
    elif lane == "hiw":
        z = np.load(A / "hiw.npz")
        state = z["state"]
        odom = z["odom"]
        time = np.arange(state[0, 0], state[-1, 0], 2e7)
        require(np.all(np.diff(state[:, 0]) > 0) and max(np.diff(state[:, 0])) < 4e7, "hiw clock")

        def interp(a):
            return np.array([np.interp(time, a[:, 0], v) for v in a[:, 1:].T]).T

        j = interp(state)[:, :29]
        o = Slerp(state[:, 0], rot(state[:, 30:]))(time)
        r = feet(m, j, o.as_euler("xyz"))
        r[:, :2] = interp(odom)[:, :2]
        r = world(r, np.zeros(2), -yaw(r[0, 3:7]))
        # HIW has scalar Dex1 grippers; explicit transfer to Dex3 via measured aperture.
        closed = np.clip(1 - interp(z["left"]) / 4.46, 0, 1)
        h = np.zeros((len(r), 14))
        h[:, :7] = closed * np.array([0, 0.7, 0.7, -1, -1.5, -1, -1.5])
        k = np.empty((0, 14))
    else:
        raise ValueError(lane)
    return r, h, k


if __name__ == "__main__":
    m = mj.MjModel.from_xml_path(str(R))
    for lane in ["hiw", "trash", "grail"]:
        r, h, k = grail(A / "grail/alcohol_0__000/source.npz") if lane == "grail" else real(lane)
        pts = landmarks(m, r, k if len(k) else h)[:, int(lane == "grail"), 1:].mean(1)
        print(
            lane,
            len(r),
            "root",
            np.round(r[0, :3], 2),
            "height",
            r[:, 2].min(),
            "hand",
            np.mean(abs(k - h)) if len(k) else None,
        )
        for i in range(0, len(r), max(10, len(r) // 16)):
            print(i, np.r_[r[i, :3], pts[i], h[i, 3 if lane != "grail" else 10]].round(2))
        for i in np.where(np.diff((abs(h[:, 3]) > 0.4).astype(int)))[0][:14]:
            print("edge", i, pts[i].round(3))

from xml.etree import ElementTree as ET
from sources import scene, initial, padded
from adapters import prepare
from sonic_transfer.source import model


def fixed(w, name, center, size):
    b = ET.SubElement(w, "body", name=name, pos=vec(center))
    ET.SubElement(
        b,
        "geom",
        type="box",
        size=vec(np.array(size) / 2),
        friction="1 .005 .0001",
        rgba=".47 .42 .37 1",
    )


def transfer(out, lane, key="alcohol_0__000", start_y=0.0, *, episode=0):
    """No source objects are driven. External scene parameters are reconstructed before integration."""
    scene(out, {})
    xml = ET.parse(out / "scene.xml")
    w = xml.findall("worldbody")[-1]
    if lane.startswith("grail"):
        import yaml

        upstream = Path.home() / "Projects/GRAIL/imports/SONIC/gear_sonic"
        cfg = upstream / "config/exp/manager/universal_token/hoi/pnp_table.yaml"
        scales = upstream / "envs/manager_env/robots/g1.py"
        conf = yaml.safe_load(cfg.read_text())["manager_env"]["config"]
        require(
            conf["object_mass"] == 0.1 and conf["use_motion_hand_actions"],
            "unverified GRAIL PnP config",
        )
        from sonic_transfer.common import sha

        raw = A / "grail" / key
        data = raw / "source.npz"
        lineage = read(raw / "lineage.json")
        rev = (
            read(F / "PhysicalAI-Robotics-Locomanipulation-GRAIL.json")["sha"]
            if key != "alcohol_0__000"
            else "official_grail_sample/local manifest SHA256"
        )
        paths = []
        for part in ["robot", "objects", "meta", "object_usd"]:
            ext = ".usd" if part == "object_usd" else ".pkl"
            file = raw / (part + ext)
            entry = lineage[part]
            require(
                sha(file) == entry["sha256"]
                and entry["link"].endswith(f"/{part}/pickup_table__{key}{ext}")
                and (rev in entry["link"] or key == "alcohol_0__000"),
                "GRAIL lineage",
            )
            paths.append(file)
        r, h, k = grail(data)
        z = np.load(data)
        action = z["hand_action_right"]
        require(
            action[0] == -1
            and action[-1] == 1
            and np.sum(np.diff(action) != 0) == 1
            and (z["hand_action_left"] == -1).all(),
            "single close required",
        )
        gain = int(lane.split("gain")[1]) / 100 if "gain" in lane else 1.0
        width = 12 if "gain" in lane else (int(lane.split("ramp")[1]) if "ramp" in lane else 0)
        if lane != "grail":
            cmds = {}
            for side, v in conf["finger_primitive"]["primitive_action_map"].items():
                flags = z["hand_action_" + side][np.arange(len(r)) // 2] >= 0
                for n, x, y in zip(v["dof_names"], v["pos_0"], v["pos_1"]):
                    cmds[n] = np.where(flags, y, x) * (0.30625 if "thumb_0" in n else 0.7)
            h = np.stack([cmds[n] for n in HAND], axis=1)
            if width:
                # Source closure timing is the midpoint of the cubic ramp.
                phase = np.clip(
                    (np.arange(len(r)) - 2 * np.argmax(z["hand_action_right"] > 0)) / width + 0.5,
                    0,
                    1,
                )
                h[:, 7:] = h[-1, 7:] * ((3 - 2 * phase) * phase**2)[:, None]
            h[:, 7:] *= gain
        pos = z["obj"][0]
        fixed(w, "table", z["table_pos"], z["table_size"])
        obj = ET.SubElement(
            w, "body", name="payload", pos=vec(pos), quat=vec(np.roll(z["quat"][0], 1))
        )
        ET.SubElement(obj, "freejoint", name="payload_free")
        # USD vertices are in meters. Use convex collision hull as required by MuJoCo.
        ET.SubElement(
            xml.find("asset"), "mesh", name="vessel", vertex=vec(z["vertices"].reshape(-1))
        )
        ET.SubElement(
            obj,
            "geom",
            type="mesh",
            mesh="vessel",
            mass=str(conf["object_mass"]),
            condim="4",
            friction=".8 .05 .005",
            rgba=".24 .43 .23 1",
        )
        t0 = int(np.argmax(z["hand_action_right"] > 0)) * 2
        meta = dict(
            source="NVIDIA-GRAIL",
            task="bottle",
            instruction="Pick up the bottle from the table and keep holding it.",
            source_end_axis=Rotation.from_quat(z["quat"][-1]).as_matrix()[:, 2],
            source_end_z=float(z["obj"][-1, 2]),
            ramp_ticks=width,
            closure_gain=gain,
            raw=str(paths[0]),
            episode=int(key.split("__")[1]),
            source_key=key,
            start_y=start_y,
            grail_data=str(data),
            source_clearance_m=float(z["clearance"]),
            raw_long_axis=int(z["raw_long_axis"]),
            conversion="Object WXYZ, robot XYZW. Rotate long local +Y to +Z where needed with inverse basis on pose. No world vertex shift.",
            revision=rev,
            inputs=list(
                map(
                    str,
                    paths[1:]
                    + [
                        data,
                        raw / "lineage.json",
                        Path.home()
                        / "Projects/GRAIL/grail/data_export/export_successful_rollouts.py",
                    ],
                )
            )
            + [
                str(cfg),
                str(scales),
                str(
                    Path.home()
                    / "Projects/GRAIL/imports/SONIC/gear_sonic/data/robots/g1/g1_43dof.usd"
                ),
            ],
            reference="25 Hz post-RL q, USD convex hull, 0.1kg pnp_table override, table from metadata. Hand order by articulation breadth first. "
            + (
                "source open/close primitives scaled per g1.py, zero order if ramp_ticks=0, otherwise cubic centered on closure"
                if lane != "grail"
                else "measured hand angles as targets"
            ),
            side=1,
            closure=t0,
        )
    elif lane in ("hiw", "trash", "trash_wbc"):
        wbc = lane == "trash_wbc"
        if wbc:
            lane = "trash"
        r, h, k = real(lane, episode)
        hiw = lane == "hiw"
        pts = landmarks(mj.MjModel.from_xml_path(str(R)), r, k if len(k) else h)[:, 0, 1:].mean(1)
        edges = np.where(np.diff((abs(h[:, 3]) > 0.4).astype(int)))[0]
        require(len(edges) >= 2, "no close release")
        t0, t1 = edges[-2:]
        pos = np.r_[pts[t0, :2], 0.79 if hiw else 0.135]
        binxy = pts[t1, :2]
        if hiw:
            fixed(w, "table", [pos[0], pos[1] - 0.155, 0.71], [0.52, 0.4, 0.04])
        obj = ET.SubElement(w, "body", name="payload", pos=vec(pos))
        ET.SubElement(obj, "freejoint", name="payload_free")
        if hiw:
            ET.SubElement(
                obj,
                "geom",
                type="cylinder",
                size=".032 .059",
                mass=".055",
                condim="4",
                friction=".8 .05 .005",
                rgba=".7 .43 .2 1",
            )
        else:
            ET.SubElement(
                obj,
                "geom",
                type="ellipsoid",
                size=".073 .065 .09",
                pos="0 0 -.044",
                mass=".085",
                rgba=".17 .28 .38 1",
            )
            ET.SubElement(
                obj,
                "geom",
                type="capsule",
                size=".021 .057",
                pos="0 0 .094",
                mass=".015",
                condim="4",
                friction=".8 .05 .005",
                rgba=".17 .28 .38 1",
            )
        height = 0.68 if hiw else 0.36
        fixed(w, "binfloor", np.r_[binxy, 0.01], [0.34, 0.34, 0.02])
        for i in range(2):
            for sign in [-1, 1]:
                off = np.zeros(2)
                off[i] = sign * 0.18
                dims = [0.38, 0.38, height]
                dims[i] = 0.02
                fixed(w, "bin_%s_%s" % (i, sign), np.r_[binxy + off, height / 2], dims)
        meta = dict(
            source="HIW-500" if hiw else "G1_Dex3_Trash_LocoManipulation",
            task="bin",
            instruction="Pick up the trash, carry it to the bin and release it into the bin.",
            raw=str(A / "hiw.mcap" if hiw else trash_path(episode)),
            episode=8 if hiw else episode,
            revision=read(F / ("HIW-500.json" if hiw else "G1_Dex3_Trash_LocoManipulation.json"))[
                "sha"
            ],
            inputs=list(
                map(
                    str,
                    [A / "hiw.npz", A / "hiw.json"]
                    if hiw
                    else [F / "trash/info.json", F / "trash/tasks.jsonl"],
                )
            ),
            reference=(
                "MCAP measured 29 joints/IMU/odom and Dex1 opening to Dex3 preset"
                if hiw
                else "v1.1 measured q, IMU, foot odometry and left hand commands without latent"
            )
            + ". Uncalibrated physical task reconstruction, rigid proxy item and bin at last closure/release, not an exact real-world scene.",
            side=0,
            closure=int(t0),
            release=int(t1),
            bin_xy=binxy,
            bin_height=height,
            proxy=True,
        )
        if wbc:
            # Retain the baseline geometry and event definitions. WBC includes extra start/end closures.
            cols = read(F / "trash/info.json")["features"]["action.wbc"]["names"]
            require(len(set(cols)) == len(cols) == 43, "WBC names")
            table = pq.read_table(meta["raw"], columns=["action.wbc"])
            cmd = np.stack(table["action.wbc"].to_numpy())[:, [cols.index(n) for n in HAND]]
            robot = mj.MjModel.from_xml_path(str(R))
            low, high = np.array([robot.joint(n).range for n in HAND]).T
            actual = np.clip(cmd, low, high)
            require(np.max(abs(actual - cmd)) < 0.005 and len(h) == len(cmd), "Dex3 hand bounds")
            meta.update(
                hand_interface="action.wbc Dex3 by name, clamp to HUMANO limits",
                teleop_edges=[int(t0), int(t1)],
                max_clamp_rad=float(abs(actual - cmd).max()),
                frames_changed=int((abs(h - cmd) > 1e-5).any(1).sum()),
                changed_after_clamp=int((abs(h - actual) > 1e-5).any(1).sum()),
                reference="G1 measured q, IMU, foot odometry and executed finger targets from action.wbc. Rigid proxy layout anchored to teleop events for matched ablation. No source body commands.",
            )
            h = actual
    else:
        raise ValueError(lane)
    xml.write(out / "scene.xml")
    m = model(out)
    heading = yaw(r[0, 3:7])
    q = initial(m, r[0, :2], [np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    ref, h = prepare(out, r, h, k, {})
    body, h = padded(q, ref, h)
    if start_y:
        require(lane.startswith("grail_gain") and r[0, 1] > 0.3, "move away from table")
        q[1] += start_y
        body[:, 1] += start_y
    meta.update(target="payload", lane=lane, object_start=pos)
    return meta, q, body, h
