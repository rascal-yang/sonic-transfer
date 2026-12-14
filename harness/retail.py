"""Dojo Main R02 retail lift using local retail collision bodies and measured handle loading."""

from pathlib import Path
import numpy as np
import mujoco as mj
from sonic_transfer.common import ROOT, read, require, sha, rot, norm

HANDLE = "R08_folding_handle"
BAR = "retail_c1462"
DECK = "retail_c264"
DESC = "Grasp the shopping basket by its handle, lift the entire basket clear of its supporting surface, and hold it steadily."
BASE = ROOT / "experiments/2026-12/13/20261213_2021_humano_replay"


def build(out, ep):
    from adapters import A, F, HERE, SCENES, dojo, import_bodies, initial, world, prepare, padded

    f, desc, r, h, k = dojo("R02", ep)
    src = SCENES / "retail"
    bundle = A / "dojo_src/runtime/scene-bundles/full40-render-control"
    mapping = bundle / "task-numbering.json"
    author = src / "task40_authoring.json"
    design = src / "task_design.json"
    require(
        read(mapping)["runtime_to_public"]["R03"] == "R02"
        and desc == DESC
        and any(v["id"] == "R03" and v["objects"] == ["R08"] for v in read(design)["tasks"]),
        "retail binding",
    )
    auth = read(author)
    require(
        all("R03" not in auth[k] for k in ("resets", "joint_resets", "layout_overrides")),
        "unapplied scene patch",
    )
    spawn = auth["robot_spawns"]["R03"]
    heading = spawn["yaw"]
    xy = spawn["xy"]
    xml = src / "scene_g1.xml"
    m = import_bodies(out, xml, ["R02", "R08"])
    q = initial(m, xy, [np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    center = d.geom(BAR).xpos.copy()
    deck = d.geom(DECK).xpos[2] + m.geom(DECK).size[2]
    require(
        m.nq == 58
        and m.opt.timestep == 0.005
        and m.nu == 43
        and abs(deck - 0.89) < 1e-5
        and np.allclose(center, [9.24, 1.93, 1.16], atol=1e-5)
        and np.allclose(m.joint(HANDLE + "_joint").range, [-np.deg2rad(100), 0])
        and abs(m.body("R08").mass[0] - 0.4) < 1e-6
        and abs(m.body(HANDLE).mass[0] - 0.06) < 1e-6
        and m.geom(BAR).bodyid[0] == m.body(HANDLE).id,
        "basket model",
    )
    close = np.linalg.norm(h[:, 7:], axis=1) > 1.5
    events = np.flatnonzero(close[1:] & ~close[:-1]) + 1
    require(
        len(events) == 1
        and events[0] > 40
        and close[events[0] :].all()
        and events[0] + 50 < len(h),
        "expect a single sustained right grasp",
    )
    ref, h = prepare(out, world(r, xy, heading), h, k, {})
    body, h = padded(q, ref, h)
    info = F / "HumanoidLab_HumanoidDojo.json"
    inputs = [
        info,
        xml,
        design,
        author,
        mapping,
        f.parent / "episodes.jsonl",
        f.parent / "info.json",
        HERE / "hand_audit.json",
        A / "inventory.json",
        F / "HumanoidLab_HumanoidDojo-Scenes/scene-bundles.json",
        bundle / "runtime_assets/tools/g1_policy_api.py",
        bundle / "runtime_assets/tools/g1_scoring_observer.py",
        bundle / "runtime_assets/humanoidbench/任务列表与评分规则_20261121.txt",
    ]
    row = dict(
        source="HumanoidDojo",
        task="basket",
        code="R02",
        runtime_task="R03",
        instruction=desc,
        episode=ep,
        raw=str(f),
        revision=read(info)["sha"],
        target=HANDLE,
        side=1,
        closure=int(events[0]),
        bar=center,
        deck=deck,
        inputs=list(map(str, inputs)),
        reference="Main 50Hz measured joints, gravity and foot odometry. Action fingers in policy API order. Authored R03 spawn and R02 counter, R08 basket and hinged handle. No scene randomization or full store. G shifts robot XY to align measured closure with horizontal handle. No source tokens.",
    )
    return row, q, body, h


def project(row, p):
    t = 65 + row["closure"]
    active = p[t - 4 : t + 10, 1]
    grasp = np.median(0.5 * (active[:, 3] + active[:, 1:3].mean(1)), axis=0)
    return np.array(row["bar"][:2]) + [row.get("grip_axis_m", 0), 0] - grasp[:2]


def clearance(m, x, deck):
    i = m.joint("R08_free").qposadr[0]
    z = x[:, i + 2]
    axes = rot(x[:, i + 3 : i + 7]).as_matrix()[:, 2, :]
    ids = np.flatnonzero(m.geom_bodyid == m.body("R08").id)
    heights = []
    for g in ids:
        local = axes @ rot(m.geom_quat[g]).as_matrix()
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            radius = abs(local) @ m.geom_size[g]
        else:
            require(m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER, "basket geometry")
            radius = norm(local[:, :2]) * m.geom_size[g, 0] + abs(local[:, 2]) * m.geom_size[g, 1]
        heights.append(z + axes @ m.geom_pos[g] - radius)
    return np.min(heights, axis=0) - deck


def score(bottom, linear, angular, side, robot_speed):
    require(
        len(bottom) >= 116
        and side.shape == (4 * len(bottom), 6)
        and all(len(v) == len(bottom) for v in (linear, angular)),
        "basket clock",
    )
    data = side.reshape(-1, 4, 6)
    finger = data[:, :, 2:5].max((1, 2)) > 0.1
    support = data[:, :, 5].max(1) > 0.01
    up = bottom >= 0.04
    first = int(finger.argmax()) if finger.any() else -1
    stable = up & finger & ~support & (linear <= 0.08) & (angular <= 0.25)
    errors = []
    for label, ok in [
        ("reset", np.max(abs(bottom[:65])) < 0.003 and support[:65].any()),
        ("grasp_before_lift", first >= 65 and (not up.any() or first <= up.argmax())),
        ("clearance", up[-50:].all()),
        ("support", not support[-50:].any()),
        ("handle", finger[-50:].all()),
        ("linear", linear[-50:].max() <= 0.08),
        ("angular", angular[-50:].max() <= 0.25),
        ("robot", robot_speed <= 0.25),
    ]:
        if not ok:
            errors.append(label)
    return dict(
        first=first,
        finger_ticks=int(finger.sum()),
        tail_finger_ticks=int(finger[-50:].sum()),
        support_tail=int(support[-50:].sum()),
        peak_clearance=float(bottom.max()),
        tail_clearance=float(bottom[-50:].min()),
        end=float(bottom[-1]),
        linear_peak_tail=float(linear[-50:].max()),
        angular_peak_tail=float(angular[-50:].max()),
        stable_tail=int(stable[-50:].sum()),
        errors=errors,
    )


def force_timing(force, t):
    data = np.asarray(force)
    require(
        data.shape[1:] == (5,) and len(data) % 4 == 0 and 10 < t < len(data) // 4 - 50,
        "force clock",
    )
    peak = int(data[:, 0].argmax())
    phases = {"approach": (0, t), "closure": (t, t + 35), "lift_and_hold": (t + 35, len(data) // 4)}
    return dict(
        peak_tick=peak // 4,
        peak_step=peak % 4,
        from_closure=peak // 4 - t,
        grip_N={
            label: float(data[start * 4 : end * 4, 0].max())
            for label, (start, end) in phases.items()
        },
        last_second_external_N=float(data[-200:, 1].max()),
    )


def evaluate(m, row, x, v, sides):
    j = m.joint("R08_free").dofadr[0]
    speed = float(norm(x[-1, :2] - x[-15, :2]) / 0.28)
    proof = score(
        clearance(m, x, row["deck"]),
        norm(v[:, j : j + 3]),
        norm(v[:, j + 3 : j + 6]),
        np.asarray(sides),
        speed,
    )
    return dict(
        basket=proof,
        physical=not proof["errors"],
        end=proof["end"],
        end_speed=speed,
        contact_frames=proof["finger_ticks"],
        first_touch=proof["first"],
    )


def freeze(record, files):
    import json
    from tools.precision import LIMITS

    files.append(Path(__file__).with_name("tools") / "precision.py")
    record["physics"]["acceptance_thresholds"]["basket_precision"] = LIMITS
    rows = record["cases"]
    require(
        all(r["task"] == "basket" for r in rows) and len({r["raw_sha"] for r in rows}) == len(rows),
        "mixed basket",
    )
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "Dojo baseline")
    files.extend(
        BASE / k for k in ("contract.sha256", "experiment.json", "hashes.json", "runtime.json")
    )
    old = read(BASE / "experiment.json")
    require(
        all(old[k] == record[k] for k in ("runtime", "control", "budget"))
        and old["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())),
        "Dojo controls",
    )
    record["physics"]["acceptance_source_and_hash"][str(Path(__file__).resolve())] = sha(
        Path(__file__)
    )
    record["physics"]["acceptance_thresholds"]["basket"] = (
        "R03 local gate. Initially supported within 3mm through preparation. Right digit force >0.1N on transverse bar before or at lift. Last 50 ticks each require digit force, entire basket bottom >=4cm over counter, no environmental support >0.01N, free body linear <=.08m/s and angular <=.25rad/s, robot terminal speed <=.25m/s. Strict bilateral source fidelity also required."
    )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Can the Dojo pickup adapter retain a grasp on a hinged shopping basket through a full stable hold?",
        planned_changes=[
            "New Main R02 source and linked retail collision scene and reset, local R03 gate, robot G instead of object XY, additional per-side precision gate. Retain HUMANO G1 Dex3 physics and PD, mode0, 50/200Hz, source hands, budget, shape limits. No comparative success rate claim."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "retail.build plus retail.project. No prompt. Authored reset then robot XY: handle center minus measured right fingertip midpoint at closure [-4,10), 1cm neighbors."
    )
    record["metrics"]["endpoint_error_definition"] = (
        "Minimum rotated lower face across all basket body boxes and cylinders less counter top, meters. Fingers and support at 200Hz, state and velocity at 50Hz."
    )

    if any("elbow_rank" in r for r in rows):
        match_ranked(record, files)


def precision(m, ref, qpos):
    from tools.precision import features, aggregate, flags

    metrics = aggregate(features(m, ref["pose"], ref["measured"], qpos[65 : 65 + len(ref["pose"])]))
    return dict(metrics=metrics, flags=flags(metrics))


SCREEN = Path(__file__).with_name("retail_screen.json")
ANCHOR = BASE.parents[1] / "14/20261214_0535_humano_replay"


def ranked(out, ep):
    r, q, b, h = build(out, ep)
    order = sorted(
        (v for v in read(SCREEN)["rows"] if v.get("elbow_gap_p10") is not None),
        key=lambda v: -v["elbow_gap_p10"],
    )
    (rank,) = [
        i
        for i, v in enumerate(order, 1)
        if v["episode"] == ep and v["sha256"] == sha(r["raw"]) and v["closure"] == r["closure"]
    ]
    r.update(elbow_rank=rank, grip_axis_m=-0.12)
    r["reference"] += (
        " G targets the horizontal bar 12cm towards the robot from its center in X. Rank by reference elbow-to-upright-basket nominal margin only."
    )
    return r, q, b, h


def match_ranked(record, files):
    for k, h in read(ANCHOR / "contract.sha256").items():
        require(sha(ANCHOR / k) == h, "R02 parent")
    prior = read(ANCHOR / "experiment.json")
    require(
        read(ANCHOR / "execution_audit.json")["passed"]
        and all(prior[k] == record[k] for k in ("budget", "runtime", "control"))
        and prior["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "R02 execution settings",
    )
    files.extend(
        ANCHOR / k
        for k in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
    )
    files.extend([SCREEN, SCREEN.parent / "tools/retail_screen.py"])
    ref = ANCHOR / "cases/dojo_R02-0/scene.xml"
    require(read(ANCHOR / "hashes.json")[str(ref)] == sha(ref), "retail scene")
    files.append(ref)
    for r in record["cases"]:
        require(
            r["grip_axis_m"] == -0.12
            and r["initial_sha"] == prior["cases"][0]["initial_sha"]
            and r["elbow_rank"] >= 1,
            "reset",
        )
    record["purpose"].update(
        baseline_paths=[str(ANCHOR)],
        hypothesis="Find stable low-impact basket demonstrations using reference elbow clearance ranking and an off-center handle target.",
        planned_changes=[
            "New source episodes and dependent references, measured finger projection aims 12cm along bar toward robot. Unchanged authored direct reset, command timing, G neighbors, gates and controls. Coverage only."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools/retail_screen.py ranks by nominal 10th percentile elbow margin. retail.ranked and retail.project with -12cm grip offset in X. No prompt."
    )
