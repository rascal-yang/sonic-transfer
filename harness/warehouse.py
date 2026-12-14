"""HumanoidDojo public I04 factory door. Isolated collision scene and source registration."""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from adapters import (
    A,
    F,
    HERE,
    SCENES,
    dojo,
    world,
    prepare,
    padded,
    initial,
    scene,
    landmarks,
    model,
    vec,
)
from sonic_transfer.common import sha, read, require

directory = SCENES / "factory"
bundle = A / "dojo_src/runtime/scene-bundles/full40-render-control"
inventory = A / "inventory.json"
LEAF = "F07_hinge"
HANDLE = "factory_c269"
JOINT = "F07_hinge_joint"
GRIP = np.array([11.043, 5.6999998 - 0.1275, 0.99968])
HINGE_Y = 5.6999998


def sources():
    inv = read(inventory)
    code = {r["path"]: r for r in inv["code_files"]}
    assets = {r["path"]: r for r in inv["asset_files"]}
    sources = []
    for rel in (
        "tools/g1_humanoidbench_door.py",
        "tools/g1_humanoidbench_tasks.py",
        "tools/configs/humanoidbench_task_overrides.json",
        "tools/g1_scoring_observer.py",
    ):
        entry = code["bundle/runtime_assets/" + rel]
        p = A / "dojo_src" / entry["source"]
        require(sha(p) == entry["sha256"], "factory runtime drift")
        sources.append(p)
    for name in ("scene_g1.xml", "task40_authoring.json", "task_design.json"):
        p = directory / name
        entry = assets["bundle/runtime_assets/humanoidbench/scenes/factory/" + name]
        require(sha(p) == entry["sha256"], "scene revision")
        sources.append(p)
    return sources


def build_scene(out):
    paths = sources()
    patch, _, overrides, _, src, authoring, design = paths
    override = read(overrides)["factory"]["I06"]
    auth = read(authoring)
    require(
        read(bundle / "task-numbering.json")["runtime_to_public"]["I06"] == "I04"
        and [v["objects"] for v in read(design)["tasks"] if v["id"] == "I06"] == [[LEAF]]
        and auth["source_sha256"] == override["source_sha256"]
        and override["horizontal_door_handle"]
        and not override["reset"]
        and not auth["joint_resets"].get("I06"),
        "task spec",
    )
    require(
        sha(patch) == "74de04a989bf916f3edd1d233c2e49530af3811021d9da2b1499f279f89154f6",
        "factory patch version",
    )
    # Match apply_mujoco in the verified full40 runtime. All visual meshes are omitted.
    orig = ET.parse(src)
    door = orig.find('.//body[@name="F07"]')
    walls = orig.find('.//body[@name="Warehouse_partitions"]')
    leaf = door.find('body[@name="F07_hinge"]')
    mass = leaf.find("inertial")
    require(float(mass.get("mass")) == 1.1 and walls.get("pos") == "0 0 0", "F07 mass and frame")
    mass.set("diaginertia", vec(np.fromstring(mass.get("diaginertia"), sep=" ") * (21.1 / 1.1)))
    mass.set("mass", "21.1")
    leaf.find("joint").set("range", vec(np.deg2rad([0, 92])))
    leaf.find("site").set("pos", ".753 -.1275 .99968")
    handle = leaf.find('geom[@name="factory_c269"]')
    handle.attrib.update(pos=".803 -.1275 .99968", size=".075 .015 .020", quat="1 0 0 0")
    ET.SubElement(
        leaf,
        "geom",
        {
            **handle.attrib,
            "name": "I06_handle_base_contact",
            "type": "cylinder",
            "size": ".025 .0625",
            "pos": ".878 -.090 .99968",
            "quat": ".7071067811865476 .7071067811865476 0 0",
        },
    )
    scene(out, {})
    root = ET.parse(out / "scene.xml")
    w = root.findall("worldbody")[-1]
    for tree in [door, walls]:
        for b in tree.iter("body"):
            for g in list(b.findall("geom")):
                if g.get("group") == "1":
                    b.remove(g)
                    continue
                require(
                    g.get("type") in ("box", "cylinder") and g.get("group") == "2",
                    "collision shapes",
                )
                for k, v in orig.find("default/geom").attrib.items():
                    g.attrib.setdefault(k, v)
                name = g.get("name")
                color = (
                    ".15 .36 .55 1"
                    if name == "factory_c266"
                    else ".9 .64 .21 1"
                    if name in (HANDLE, "I06_handle_base_contact")
                    else ".53 .59 .64 1"
                    if tree is walls
                    else ".28 .33 .38 1"
                )
                g.set("rgba", color)
        w.append(tree)
    ex = ET.SubElement(root.getroot(), "contact")
    exclusions = [
        v
        for v in orig.iter("exclude")
        if {v.get("body1"), v.get("body2")} <= {"F07", LEAF, "Warehouse_partitions"}
    ]
    for v in exclusions:
        ex.append(v)
    root.write(out / "scene.xml")
    m = model(out)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    require(
        np.allclose(d.geom(HANDLE).xpos, GRIP)
        and m.body(LEAF).mass[0] == 21.1
        and np.allclose(m.joint(JOINT).range, [0, np.deg2rad(92)])
        and m.nq == 51,
        "compiled warehouse scene",
    )
    return m, paths


def stance(m, r, measured):
    pts = landmarks(m, r, measured)[:, 1, 1:].mean(1)
    # A pause near lever height preceding the sustained push.
    n = len(r)
    speed = np.linalg.norm(np.gradient(pts, axis=0), axis=1) * 50
    error = abs(pts[:, 2] - GRIP[2]) + 0.06 * speed + np.maximum(0.35 - pts[:, 0], 0)
    k = (
        np.argmin(np.convolve(error, np.ones(41) / 41, "valid")[int(n * 0.2) : int(n * 0.62)])
        + int(n * 0.2)
        + 20
    )
    palm = np.median(pts[k - 15 : k + 16, :2], axis=0)
    # Align estimated handle touch and keep the sampled crossing within the aperture.
    scores = []
    for deg in range(47, 108):
        theta = np.deg2rad(deg)
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        xy = GRIP[:2] - R @ palm
        path = r[:, :2] @ R.T + xy
        near = path[abs(path[:, 1] - HINGE_Y) < 0.18]
        cost = (
            (np.mean(abs(near[:, 0] - 10.86)) if len(near) else 1.0)
            + 0.22 * abs(path[-1, 0] - 10.86)
            + 2 * max(0, 6.10 - path[-1, 1])
            + 0.12 * abs(theta - np.pi / 2)
        )
        scores.append((cost, deg, xy, path))
    cost, deg, xy, path = min(scores, key=lambda a: a[0])
    return (
        xy,
        np.deg2rad(deg),
        dict(
            source_tick=int(k),
            estimated_handle=palm.tolist(),
            degrees=deg,
            xy=xy.tolist(),
            end=path[-1].tolist(),
            cost=float(cost),
        ),
    )


def build(out, ep):
    f, desc, r, h, measured = dojo("I04", ep)
    require(desc == "Open the door and enter the warehouse", "source task")
    m, paths = build_scene(out)
    xy, heading, alignment = stance(m, r, measured)
    q = initial(m, xy, [np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    r = world(r, xy, heading)
    ref, h = prepare(out, r, h, measured, {})
    b, h = padded(q, ref, h)
    row = dict(
        source="HumanoidDojo",
        task="warehouse",
        target=LEAF,
        instruction=desc,
        code="I04",
        runtime_task="I06",
        episode=ep,
        raw=str(f),
        revision=read(F / "HumanoidLab_HumanoidDojo.json")["sha"],
        alignment=alignment,
        inputs=list(
            map(
                str,
                [
                    *paths,
                    inventory,
                    bundle / "task-numbering.json",
                    bundle / "runtime_assets/tools/g1_policy_api.py",
                    f.parent / "info.json",
                    f.parent / "episodes.jsonl",
                    HERE / "hand_audit.json",
                ],
            )
        ),
        reference="I04 source measured joints, gravity, stance-foot odometry. Estimate yaw and XY from the hand pause near lever height and the crossing path. Original hand commands in API order. Same 65/35 preparation and hold. No source tokens.",
        prediction="Handle engagement and forward steps should open the factory door and admit full body passage. Monitor contact on frame, failure to cross, source gait distortion and terminal speed.",
    )
    return row, q, b, h


def delta(row, p):
    t = 65 + row["alignment"]["source_tick"]
    return GRIP[:2] - np.median(p[t - 15 : t + 16, 1, 1:, :2].mean(1), axis=0)


def bounds(m, x):
    """Conservative collision AABBs of the full robot at 50 Hz, including extremities."""
    ids = np.flatnonzero(
        (m.body_rootid[m.geom_bodyid] == m.body("pelvis").id)
        & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    )
    from sonic_transfer.common import rot

    a = m.geom_aabb[ids]
    axes = rot(m.geom_quat[ids]).as_matrix()
    offsets = m.geom_pos[ids] + (axes @ a[:, :3, None])[:, :, 0]
    d = mj.MjData(m)
    out = []
    for q in x:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        # Only transforms are needed. Compose body and local geom frames.
        R = d.xmat[m.geom_bodyid[ids]].reshape(-1, 3, 3)
        p = d.xpos[m.geom_bodyid[ids]] + (R @ offsets[:, :, None])[:, :, 0]
        extent = (abs(R @ axes) @ a[:, 3:, None])[:, :, 0]
        out.append(
            [
                (p[:, 0] - extent[:, 0]).min(),
                (p[:, 0] + extent[:, 0]).max(),
                (p[:, 1] - extent[:, 1]).min(),
            ]
        )
    return np.array(out)


def evaluate(m, x, v, contacts):
    """I04 task adaptation. Full crossing, no fall and direct handle engagement."""
    box = bounds(m, x)
    plane = box[:, 2] - HINGE_Y
    aperture = (box[:, 0] >= 10.24 - 0.08) & (box[:, 1] <= 11.274 + 0.08)
    angle = x[:, m.joint(JOINT).qposadr[0]]
    vel = np.linalg.norm(v[:, :3], axis=1)
    return score(x[:, 1] - HINGE_Y, plane, aperture, angle, vel, contacts)


def score(pelvis, plane, aperture, angle, vel, contacts):
    grip = np.asarray(contacts)[:, 0].reshape(-1, 4).max(1)
    hits = np.flatnonzero(grip > 0.1)
    early = hits[angle[hits] <= 0.65]
    longest = 0
    if len(early):
        longest = max(map(len, np.split(early, np.flatnonzero(np.diff(early) > 1) + 1)))
    opened = np.flatnonzero(angle >= 0.65)
    crossing = np.flatnonzero((pelvis[1:] >= 0) & (pelvis[:-1] < 0)) + 1
    warnings = []
    first = int(hits[0]) if len(hits) else -1
    if first < 65 or len(hits) < 2 or angle[first] > 0.15:
        warnings.append("no_early_handle_contact")
    if (
        len(opened) == 0
        or first < 0
        or first >= opened[0]
        or np.max(np.convolve((angle >= 0.65).astype(int), np.ones(50, dtype=int), "valid")) < 50
    ):
        warnings.append("no_sustained_opening")
    if (
        pelvis[0] >= -0.15
        or not len(crossing)
        or not len(opened)
        or opened[0] > crossing[0]
        or not aperture[crossing].all()
        or np.any(angle[crossing] < 0.65)
    ):
        warnings.append("no_controlled_crossing")
    if min(plane[-50:]) < 0.08:
        warnings.append("not_fully_through")
    if max(vel[-50:]) > 0.08:
        warnings.append("not_settled")
    return dict(
        warnings=warnings,
        handle_ticks=len(hits),
        handle_last=int(hits[-1]) if len(hits) else None,
        early_handle_run=int(longest),
        early_handle_angle_max=float(max(angle[early])) if len(early) else None,
        angle_gain_during_handle=float(np.diff(np.r_[0, angle])[early].sum()),
        peak_handle_tick=int(grip.argmax()) if len(hits) else None,
        handle_first=first,
        angle_at_handle=float(angle[first]) if first >= 0 else None,
        handle_peak_N=float(grip.max()),
        angle_peak=float(angle.max()),
        angle_end=float(angle[-1]),
        opened=int(opened[0]) if len(opened) else -1,
        crossed=int(crossing[0]) if len(crossing) else -1,
        aperture_at_crossing=bool(len(crossing) and aperture[crossing].all()),
        tail_plane_min_m=float(min(plane[-50:])),
        final_plane_m=float(plane[-1]),
        pelvis_end_m=float(pelvis[-1]),
        tail_speed_peak=float(max(vel[-50:])),
        tail_speed_p95=float(np.percentile(vel[-50:], 95)),
    )


def freeze(folder, record, files):
    from sources import DAY

    base = DAY / "20261213_2017_humano_replay"
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "Dojo baseline")
    old = read(base / "experiment.json")
    require(
        old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["control"] == record["control"]
        and old["budget"] == record["budget"]
        and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"],
        "Dojo settings",
    )
    files.extend(base / k for k in ("experiment.json", "contract.sha256", "hashes.json"))
    require(all(r["task"] == "warehouse" for r in record["cases"]), "warehouse cohort")
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "New task rollout against the Dojo H04 architecture, not an algorithm comparison. Use I04 recordings, estimated alignment from right hand pause and crossing path, F07+partition geometry with task override, and I06 phase gates. Only episode changes across cases. Direct command control followed by fixed tape at predicted XY and 12 one or two cm neighboring resets. No change to robot, PD, command generation, hands, physics clock or quality thresholds."
        ],
        known_confounders=[
            "Occluded geometry omitted outside door and partition. Estimated initial registrations, foot odometry, HUMANO 200 Hz integration and G1 collision geometry differ from benchmark. No score equivalence claim."
        ],
    )
    record["physics"]["acceptance_thresholds"]["warehouse"] = (
        "Hand on horizontal lever or base >0.1N two ticks, first after preparation, angle <=.15 at contact, open >=.65 rad for 50 frames and by crossing. Pelvis must enter from outside through aperture at >=.65, robot collision geometry clears hinge plane by 8cm and 3D pelvis speed <=.08m/s for last 50 ticks. 50Hz post-step, raw contacts at 200 Hz."
    )
    record["physics"]["acceptance_source_and_hash"][str(Path(__file__))] = sha(__file__)
    record["physics"]["factory"] = (
        "I06 horizontal lever override, 21.1kg, 0..92 degrees, leaf COM unchanged, armature .0001, damping .12, frictionloss .025, doorframe collision exclusions from source. No latch."
    )
    record["metrics"]["endpoint_error_definition"] = (
        "warehouse.score and dynamics.simulate. Report peak angle rad, entry tick, aperture, minimum signed clearance m and peak speed m/s over last second. No IK."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "warehouse.stance and delta deterministic geometry, no prompt"
    )
