"""SIMPLE Teleop actuator transfer. Compare against the complete 1652 hand-gain control."""

from pathlib import Path
import numpy as np
import mujoco as mj
import pyarrow.parquet as pq
from sonic_transfer.common import BODY, HAND, H, S, read, require, sha, indices, save
from sonic_transfer.source import model
from sources import DAY, HERE, teleop

BASE = DAY / "20261213_1652_teleop_hand_xy"
SRC = HERE / "inputs/teleop"
JOINT = "articulate_joint_0"
HANDLE = "link_0_collision"
TASK = S / "src/simple/tasks/g1_wholebody_open_faucet_teleop.py"
XML = H / "data/assets/articulated/004/output_mjcf/004.xml"


def build(case, ep):
    row, q, b, h = teleop(case, ep)
    require(row["task"] == "faucet" and row["asset"] == "4", "SIMPLE task")
    t = pq.read_table(row["raw"])

    def col(k):
        return np.stack(t[k].to_numpy())

    require(
        np.array_equal(col("frame_index"), np.arange(len(t))) and np.all(col("task_index") == 6),
        "source timeline",
    )
    measured = col("observation.hand_joints")
    pose = b[65:-36].copy()
    pose[:, 7:] = np.c_[col("observation.leg_joints"), col("observation.arm_joints")]
    np.savez_compressed(case / "reference.npz", pose=pose, measured=measured)
    h[:, 7:] *= 0.62
    c = np.flatnonzero(np.linalg.norm(measured[:, 7:], axis=1) > 1.0)
    require(len(c) > 5, "right hand event")
    m = model(case)
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    g = m.geom(HANDLE).id
    require(
        m.geom_bodyid[g] == m.joint(JOINT).bodyid[0]
        and m.joint(JOINT).type[0] == mj.mjtJoint.mjJNT_HINGE,
        "moving handle",
    )
    j = m.geom_dataid[g]
    verts = (
        m.mesh_vert[m.mesh_vertadr[j] : m.mesh_vertadr[j] + m.mesh_vertnum[j]]
        @ d.geom_xmat[g].reshape(3, 3).T
        + d.geom_xpos[g]
    )
    anchor = d.xanchor[m.joint(JOINT).id]
    axis = d.xaxis[m.joint(JOINT).id]
    radius = np.linalg.norm(np.cross(verts - anchor, axis), axis=1)
    tip = verts[radius > radius.max() * 0.82].mean(0)
    row.update(
        lane="simple_turn",
        closure=int(c[0]),
        right_finger_gain=0.62,
        tip=tip.tolist(),
        axis=axis.tolist(),
        anchor=anchor.tolist(),
        inputs=list(map(str, [SRC / f"{ep}.json", SRC / "sha.txt", SRC / "info.json", TASK, XML])),
        reference="1652 SIMPLE-Teleop reconstructed odometry and yaw, 29 observed joints and measured Dex3 for scoring. Original right-hand targets scaled by .62. Mode0, no original token input. G projects measured fingers onto the moving lever at closure.",
    )
    return row, q, b, h


def check(folder, record, files):
    for f, v in read(BASE / "contract.sha256").items():
        require(sha(BASE / f) == v, "1652 contract")
    old = read(BASE / "experiment.json")
    hashes = read(BASE / "hashes.json")
    files.extend(
        BASE / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "runtime.json",
            "execution_audit.json",
        )
    )
    require(
        read(BASE / "execution_audit.json")["passed"]
        and old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"],
        "1652 runtime",
    )
    for row in record["cases"]:
        case = folder / "cases" / row["name"]
        parent = BASE / "cases" / str(row["episode"])
        prev = read(parent / "profile.json")
        for p in [parent / k for k in ("input.npz", "scene.xml", "profile.json")] + [
            Path(row["raw"]),
            *[Path(k) for k in row["inputs"] if Path(k) != XML],
        ]:
            require(sha(p) == hashes[str(p)], "1652 source " + str(p))
            files.append(p)
        require(
            sha(parent / "scene.xml") == sha(case / "scene.xml")
            and all(
                prev[k] == row[k] or (k == "body_sha" and "sweep_cm" in row)
                for k in (
                    "source",
                    "episode",
                    "asset",
                    "right_finger_gain",
                    "raw_sha",
                    "body_sha",
                    "initial_sha",
                    "hand_sha",
                    "revision",
                    "ticks",
                )
            ),
            "input drift",
        )
        direct = read(parent / "try00/result.json")
        require(
            direct["status"] == "complete" and direct["hand_sha"] == row["hand_sha"], "calibration"
        )
        files.append(parent / "try00/result.json")
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Predict robot XY from the measured hand and moving lever geometry to reach the native faucet threshold without a high impact.",
        planned_changes=[
            "Only XY proposals replace the old absolute table. Direct control is byte-checked. Additional source fidelity, lever contact and stability checks are admission filters. No historical rate comparison."
        ],
    )
    record["physics"]["acceptance_source_and_hash"].update(
        {str(f): sha(f) for f in [TASK, Path(__file__)]}
    )
    record["physics"]["acceptance_thresholds"]["faucet"] = (
        "SIMPLE abs(j0)>.7 last 15 ticks; 2+ finger force frames on moving lever from tick 65, by first threshold crossing, <.03rad before first contact; abs speed <=.25rad/s last 15; robot end speed <=.25m/s."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "simple_turn.py and runner.py. Project -4..+9 ticks around closure, fixed token and hands, robot XY center and 1cm G neighbors."
    )

    if any("sweep_cm" in r for r in record["cases"]):
        compare(
            folder,
            record,
            files,
            SIDE,
            lambda r: "simple_faucet-" + str(r["episode"]) + "-side",
            lambda m, b, r: sweep(m, b, r)[0],
        )
        for r in record["cases"]:
            prior = read(
                SIDE / "cases" / ("simple_faucet-" + str(r["episode"]) + "-side") / "profile.json"
            )
            require(r["contact_bias"] == prior["contact_bias"], "placement drift")
        record["purpose"].update(
            hypothesis="Extra wrist travel along the handle tangent may improve rotation after contact.",
            planned_changes=[
                "Only right-arm DLS posture offset, 40 tick cubic from closure in -Y. Size per sweep_cm. Recompute same G from measured hand. Source fidelity measured against unmodified pose. No original latent."
            ],
        )
        record["metrics"]["endpoint_error_definition"] = (
            "Faucet lever angle rad, original source comparison and wrist IK residual separately logged."
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] += (
            " Offline right wrist DLS in clearance.py, mode0 online."
        )
    elif any("contact_bias" in r for r in record["cases"]):
        compare(folder, record, files, CONTROL, lambda r: "simple_faucet-" + str(r["episode"]))
        record["purpose"].update(
            hypothesis="Finger center offset to one side enables torque on the lever",
            planned_changes=[
                "Only placement center. Same observed closure landmarks plus XY bias [41,36] mm (539), [26,36] mm (540, less clearance of left hand at table). Preserve command hashes, no changes to motion or acceptance."
            ],
        )


def project(row, p):
    t = 65 + row["closure"]
    point = np.median(p[t - 4 : t + 10, 1, 1:, :].mean(1), axis=0)
    return np.array(row["tip"][:2]) - point[:2] + row.get("contact_bias", [0, 0])


def quality(angle, velocity, contact):
    hit = np.flatnonzero(contact)
    ok = np.abs(angle) > 0.7
    peak = float(np.max(np.abs(velocity[-15:])))
    first = int(hit[0]) if len(hit) else -1
    before = float(np.max(abs(angle[:first]), initial=0)) if len(hit) else None
    return dict(
        first=first,
        lever_ticks=len(hit),
        pre_motion=before,
        tail_speed=peak,
        passed=bool(
            len(hit) >= 2
            and 65 <= first <= ok.argmax()
            and before < 0.03
            and ok[-15:].all()
            and peak <= 0.25
        ),
    )


def diagnostics(m, row, x):
    from adapters import landmarks

    p = landmarks(m, np.c_[x[:, :7], x[:, indices(m, BODY)]], x[:, indices(m, HAND)])
    t = 65 + row["closure"]
    return [
        [
            k,
            *p[k, 1, 1:, :].mean(0).round(5).tolist(),
            round(float(x[k, m.joint(JOINT).qposadr[0]]), 5),
        ]
        for k in range(t - 110, min(len(x), t + 91), 10)
    ]


CONTROL = DAY.parent / "14/20261214_0402_humano_replay"


def side_build(case, ep):
    r, q, b, h = build(case, ep)
    # Calibrated approach offsets in the table frame. Episode 540 has less left-hand clearance.
    r.update(contact_bias=[0.041 if ep == 539 else 0.026, 0.036])
    r["reference"] += " G center shifted inwards and toward +Y for tangential push."
    return r, q, b, h


def compare(folder, record, files, base, prior_name, body_fn=None):
    old = read(base / "experiment.json")
    frozen = read(base / "hashes.json")
    audit = read(base / "execution_audit.json")
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "parent contract")
    require(
        audit["passed"]
        and all(old[k] == record[k] for k in ("control", "runtime", "budget"))
        and all(
            old["physics"][k] == record["physics"][k]
            for k in ("pd_parameters", "acceptance_thresholds")
        ),
        "parent settings",
    )
    files.extend(
        base / k
        for k in (
            "experiment.json",
            "execution_audit.json",
            "contract.sha256",
            "hashes.json",
            "runtime.json",
            "physics.json",
        )
    )
    require(sha(base / "physics.json") == frozen[str(base / "physics.json")], "physics drift")
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        p = base / "cases" / prior_name(r)
        require(
            read(p / "done.json") == audit["cases"][p.name]
            and not read(p / "done.json")["selected"],
            "need failed control",
        )
        for file in ("input.npz", "reference.npz", "scene.xml", "profile.json"):
            f = p / file
            require(sha(f) == frozen[str(f)], "parent drift")
            files.append(f)
        a = read(p / "profile.json")
        require(
            all(
                a[k] == r[k]
                for k in (
                    "raw_sha",
                    "initial_sha",
                    "hand_sha",
                    "tip",
                    "closure",
                    "ticks",
                    "right_finger_gain",
                    "axis",
                    "anchor",
                    "revision",
                )
            )
            and sha(p / "scene.xml") == sha(c / "scene.xml")
            and read(folder / "physics.json")[c.name] == read(base / "physics.json")[p.name],
            "matched scene",
        )
        for file in ("reference.npz", "input.npz"):
            with np.load(p / file) as prev, np.load(c / file) as new:
                exp = dict(prev)
                if body_fn and file == "input.npz":
                    exp["body"] = body_fn(model(c), prev["body"], r)
                require(
                    new.files == prev.files
                    and all(np.array_equal(new[k], v) for k, v in exp.items()),
                    "input drift",
                )
    record["purpose"]["baseline_paths"] = [str(base)]


SIDE = DAY.parent / "14/20261214_0403_humano_replay"


def sweep(m, b, r):
    from clearance import vertical

    amp = r["sweep_cm"] * 0.01
    t = r["closure"] + 65
    knots = {
        "left": [(0, 0), (len(b) - 1, 0)],
        "right": [(0, 0), (t, 0), (t + 40, amp), (len(b) - 1, amp)],
    }
    out, log = vertical(m, b, knots, direction=np.array([0.0, -1.0, 0.0]))
    require(
        np.array_equal(b[:, :29], out[:, :29]) and np.array_equal(b[: t + 1], out[: t + 1]),
        "IK scope",
    )
    return out, log


def turn_build(case, ep, amt):
    row, q, b, h = side_build(case, ep)
    row.update(sweep_cm=amt)
    row["reference"] += (
        f" Relative to 0403 add offline DLS right wrist -Y sweep {amt} cm at measured finger closure over 40 ticks and hold. No other adjustment."
    )
    b, log = sweep(model(case), b, row)
    save(case / "ik.json", log)
    return row, q, b, h
