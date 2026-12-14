"""Reuse a certified SIMPLE-MP pose plan, never its latent. Re-measure contact every run."""

from pathlib import Path
import shutil
import mujoco as mj
import numpy as np
from sonic_transfer.common import BODY, ROOT, read, require, sha, digest, indices
from sonic_transfer.source import model, geometry
from sonic_transfer.planning import placements, ramp
from sonic_transfer import quality

DAY = ROOT / "experiments/2026-12/13"
ORIGINS = {215: "1417", 216: "1417", 217: "1645"}
REV = "1f337278c9e8753c98c3c09cdb2bf16ad9d699a6"


def parent(ep):
    root = DAY / f"20261213_{ORIGINS[ep]}_simple_transfer_v1"
    c = root / "cases" / str(ep)
    return c / read(c / "done.json")["selected"]


def inputs(ep):
    p = parent(ep)
    root = p.parents[2]
    case = p.parent
    for f, h in read(root / "contract.sha256").items():
        require(sha(root / f) == h, "can contract")
    hashes = read(root / "hashes.json")
    (raw,) = [Path(k) for k in hashes if k.endswith(f"/episode_{ep:06}.parquet")]
    files = [
        root / f
        for f in (
            "contract.sha256",
            "experiment.json",
            "execution_audit.json",
            "hashes.json",
            "physics.json",
            "runtime.json",
        )
    ]
    for f in [
        case / "input.npz",
        case / "scene.xml",
        case / "source.json",
        raw,
        Path(quality.__file__),
    ]:
        require(sha(f) == hashes[str(f)], "can frozen asset " + str(f))
        files.append(f)
    a = read(p / "replay.json")
    plan = read(p / "plan.json")
    fixed = case / plan["parent"]
    direct = read(fixed / "plan.json")
    files.extend(
        [
            case / "done.json",
            fixed / "plan.json",
            fixed / "result.json",
            p / "plan.json",
            p / "replay.json",
            p / "evidence.npz",
        ]
    )
    require(
        read(root / "execution_audit.json")["passed"]
        and a["certified"]
        and all(a["matched"].values())
        and direct["shoulder_roll"] == 0.21
        and read(fixed / "result.json")["token_sha"] == a["token_sha"],
        "MP seed",
    )
    with (
        np.load(case / "input.npz") as z,
        np.load(p / "evidence.npz") as e,
        np.load(p / "commands.npz") as cmd,
    ):
        body = e["body"]
        h = cmd["hands"]
        initial = cmd["initial"]
        require(
            digest(body) == direct["body_sha"] == plan["body_sha"]
            and digest(initial) == a["initial_sha"]
            and digest(h) == a["hand_sha"] == direct["hand_sha"]
            and digest(e["qpos"]) == a["trace_sha"]
            and digest(e["forces"]) == a["force_sha"]
            and digest(e["other"]) == a["other_force_sha"],
            "MP baseline arrays",
        )
        ref = z["source"]
        hand = z["source_hand"]
    files.append(p / "commands.npz")
    require(
        np.array_equal(initial, plan["initial"])
        and len(ref) + 215 == len(h)
        and len(h) + 1 == len(body),
        "MP alignment",
    )
    return p, raw, files, initial, body, h, ref, hand


CONTROL = ROOT / "experiments/2026-12/14/20261214_0454_humano_replay_02"


def adjust(b, roll, pitch):
    require(BODY[15:17] == ("left_shoulder_pitch_joint", "left_shoulder_roll_joint"), "arm order")
    require(pitch == 20 or (roll == 11 and pitch in (0, 5, 10, 15)), "pitch requires roll11")
    b[:, 23] += (roll * 0.01 - 0.21) * ramp(np.arange(len(b)), 20, 100)
    if pitch != 20:
        b[:, 22] += (0.20 - pitch * 0.01) * ramp(np.arange(len(b)), 5, 53)


PITCH_CONTROL = CONTROL.with_name("20261214_0457_humano_replay")


def elbow_offset(b, elbow):
    require(BODY[25] == "right_elbow_joint" and elbow in (5, 10), "elbow plan")
    b[:, 32] += elbow * 0.01 * ramp(np.arange(len(b)), 80, 123)


def build(out, ep, roll, pitch=20, elbow=0):
    require(roll in (5, 11, 15), "MP clearance")
    p, raw, files, q, b, h, pose, measured = inputs(ep)
    shutil.copyfile(p.parent / "scene.xml", out / "scene.xml")
    np.savez_compressed(out / "reference.npz", pose=pose, measured=measured)
    adjust(b, roll, pitch)
    if elbow:
        require(ep == 216 and pitch == 10 and roll == 11, "elbow control")
        elbow_offset(b, elbow)
    m = model(out)
    require(
        m.joint(BODY[25]).range[0]
        <= b[:, 32].min()
        <= b[:, 32].max()
        <= m.joint(BODY[25]).range[1],
        "elbow range",
    )
    lo, hi = m.joint(BODY[16]).range
    require(
        m.joint(BODY[15]).range[0] <= b[:, 22].min() <= b[:, 22].max() <= m.joint(BODY[15]).range[1]
        and lo <= min(b[:, 23]) <= max(b[:, 23]) <= hi
        and m.body("target").jntnum[0] == 1
        and m.jnt_qposadr[m.body("target").jntadr[0]] == 50,
        "MP layout",
    )
    src = read(p.parent / "source.json")
    row = dict(
        source="SIMPLE-MP",
        task="can",
        lane="mp_can",
        instruction="pick up and hold the chips can with the right hand",
        episode=ep,
        side=1,
        raw=str(raw),
        inputs=list(map(str, files)),
        revision=REV,
        mp_seed=str(p),
        roll=roll,
        pitch=pitch,
        elbow=elbow,
        closure=int(src["close"]),
        object_start=q[50:53],
        reference=(
            f"Matched to {CONTROL.name} roll11. Only change left shoulder pitch from -.20 to {-pitch * 0.01} rad. No source tokens."
            if pitch != 20
            else "Frozen DLS pose and hand plan of same source. Change only left shoulder roll clearance from .21 rad; preserve original pitch/roll corrections. Original measured joint pose for scoring. No source tokens."
        ),
    )
    if elbow:
        row["reference"] = (
            f"Matched to {PITCH_CONTROL.name} 216 roll11-p10. Only change right elbow by +{elbow * 0.01} rad using a cosine ramp from tick 80 to 123. No source tokens."
        )
    return row, q, b, h


def wrist_trace(m, x):
    d = mj.MjData(m)
    w = []
    for q in x:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        w.append(geometry(m, d))
    return np.stack(w)


def sites(m, row, x):
    p = Path(row["mp_seed"])
    with np.load(p / "evidence.npz") as z, np.load(p.parent / "input.npz") as orig:
        require(digest(z["qpos"]) == read(p / "replay.json")["trace_sha"], "template drift")
        ref = wrist_trace(m, z["qpos"])
        require(np.array_equal(ref, z["wrist"]), "MP wrist frame")
        coords = placements(
            np.asarray(row["initial"]), orig["initial"], row["closure"], ref, wrist_trace(m, x[1:])
        )
    return (coords - np.array(row["initial"][50:52])).tolist()


def measure(m, d, names, rob, fl):
    # Same six target channels and five auxiliary channels as 1317.
    f = np.zeros(11)
    side = np.zeros(3)
    force = np.empty(6)
    for ii, con in enumerate(d.contact):
        x, y = con.geom
        if not rob[x] and not rob[y] and "target" not in (names[x], names[y]):
            continue
        if rob[y] or (not rob[x] and names[y] == "target"):
            x, y = y, x
        u = names[x]
        v = "floor" if y == fl else names[y]
        mj.mj_contactForce(m, d, ii, force)
        fn = float(force[0])
        if u == "target" and v == "table2":
            f[10] = 1
        if fn <= 0.1 or ("ankle_roll" in u and v == "floor"):
            continue
        if u == "target":
            j = {"table": 3, "table2": 4, "floor": 5}.get(v, 6)
        elif rob[y]:
            j = 9 if "_hand_" in u and "_hand_" in v and u[:4] == v[:4] else 8
        elif v == "target" and u.startswith("right_") and ("_hand_" in u or "wrist_yaw" in u):
            j = 0 if "thumb" in u else 1 if "index" in u or "middle" in u else 2
        elif v == "floor":
            j = 7
        else:
            j = 6
        f[j] += fn
        if j == 6:
            side[
                0
                if v == "target" and u.startswith("left_")
                else 1
                if u.startswith("right_hand") and v == "table"
                else 2
            ] += fn
    return f, side


def assess(m, a, x, v, wrist, observed):
    ff, other = map(np.stack, zip(*observed))
    data = dict(
        qpos=x[1:],
        vel=v[1:, 49:55],
        wrist=wrist_trace(m, x[1:]),
        left=np.array(wrist)[:, 0],
        forces=ff,
        other=other,
    )
    a["foot_slip_p95"] = a["metrics"]["foot_slip_p95"]
    quality.assess(m, a, data)
    f = ff.reshape(len(x) - 1, 4, 11)
    simultaneous = ((f[:, :, 0] > 0.2) & (f[:, :, 1] > 0.2)).any(1)
    other_free = (other[:, 0] <= 0.1).all()
    a["can_audit"] = dict(
        force=digest(ff),
        other=digest(other),
        last_50_simultaneous=int(simultaneous[-50:].sum()),
        terminal_simultaneous=bool(simultaneous[-1]),
        no_left_target=bool(other_free),
        settle=a["settle"],
        native=a["native_endpoint"],
    )
    a["physical"] = bool(
        a["physical"] and other_free and simultaneous[-50:].sum() >= 40 and simultaneous[-1]
    )
    a.update(
        accepted=a["physical"] and a["quality"], end=a["end_lift"], contact_frames=a["hand_frames"]
    )
    if not a["physical"]:
        a["reason"] = "MP physical or same-substep opposition"
    return a


def freeze(folder, record, files):
    from tools.precision import LIMITS as local_limits

    here = Path(__file__).parent
    files.extend(
        here / "tools" / f
        for f in ("precision.py", "training.py", "dataset.py", "review_washer.py")
    )
    record["physics"]["acceptance_thresholds"]["mp_local"] = local_limits
    record["control"]["stage_interfaces"][0].update(
        ik_used=True,
        target_source="Inherited offline DLS-calibrated body reference and hand plan. Measured mode0 only at runtime, no IK fallback.",
    )
    rows = record["cases"]
    require(
        all(r["task"] == "can" for r in rows)
        and len({(r["roll"], r["pitch"], r["elbow"]) for r in rows}) == 1,
        "MP cohort",
    )
    bases = []
    for r in rows:
        ep = r["episode"]
        c = folder / "cases" / r["name"]
        p, raw, _, q, b, h, pose, measured = inputs(ep)
        root = p.parents[2]
        bases.append(str(root))
        old = read(root / "experiment.json")
        adjust(b, r["roll"], r["pitch"])
        if r["pitch"] != 20:
            from tools.training import frozen, check

            comparison = PITCH_CONTROL if r["elbow"] else CONTROL
            baseline = frozen(comparison)
            key = f"mp_can-{ep}-roll11"
            if r["elbow"]:
                key += "-p10"
                elbow_offset(b, r["elbow"])
            control = comparison / "cases" / key
            profile = read(comparison / "experiment.json")
            (oldrow,) = [row for row in profile["cases"] if row["name"] == key]
            check(control / "input.npz", baseline)
            require(
                read(comparison / "execution_audit.json")["passed"]
                and all(
                    oldrow[k] == r[k]
                    for k in (
                        "initial_sha",
                        "hand_sha",
                        "raw_sha",
                        "closure",
                        "prefix",
                        "tail",
                        "ticks",
                        "roll",
                        "mp_seed",
                    )
                )
                and read(comparison / "physics.json")[key] == read(folder / "physics.json")[c.name]
                and profile["runtime"]["model_hashes"] == record["runtime"]["model_hashes"],
                "pitch controls",
            )
            with np.load(control / "input.npz") as z:
                expected = z["body"]
                require(digest(expected) == oldrow["body_sha"], "pitch baseline body")
                if r["elbow"]:
                    require(oldrow["pitch"] == r["pitch"] == 10, "elbow baseline")
                    elbow_offset(expected, r["elbow"])
                else:
                    expected[:, 22] += (0.20 - r["pitch"] * 0.01) * ramp(
                        np.arange(len(expected)), 5, 53
                    )
                require(np.array_equal(expected, b), "pitch factor")
            files.extend(
                [
                    comparison / n
                    for n in (
                        "contract.sha256",
                        "experiment.json",
                        "hashes.json",
                        "execution_audit.json",
                        "physics.json",
                    )
                ]
                + [control / "input.npz"]
            )
        require(
            digest(q) == r["initial_sha"]
            and digest(b) == r["body_sha"]
            and digest(h) == r["hand_sha"]
            and r["raw_sha"] == sha(raw)
            and r["tail"] == 150,
            "MP changes",
        )
        with np.load(c / "reference.npz") as z:
            require(
                np.array_equal(z["pose"], pose) and np.array_equal(z["measured"], measured),
                "MP scoring",
            )
        require(
            sha(c / "scene.xml") == sha(p.parent / "scene.xml")
            and read(folder / "physics.json")[c.name] == read(root / "physics.json")[str(ep)],
            "MP scene",
        )
        require(
            old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
            and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"]
            and all(
                old["physics"]["acceptance_thresholds"][k] == v for k, v in quality.LIMITS.items()
            ),
            "MP runtime",
        )
    record["physics"]["acceptance_thresholds"].update(
        can=old["physics"]["acceptance_thresholds"],
        can_extra="require right thumb & index or middle each >0.2N in same substep for >=40/50 ticks including last, no left target. Additional strict local-arm screen to publish.",
    )
    record["physics"]["acceptance_source_and_hash"][str(Path(__file__))] = sha(__file__)
    record["purpose"].update(
        baseline_paths=sorted(set(bases)),
        hypothesis="Reducing left shoulder clearance may preserve right grasp while bringing left wrist closer to the measured source.",
        planned_changes=[
            "For each source, start at that certified can XY. Compared with the original selected G result, only change left shoulder roll clearance in body plan. Re-encode online from this XY instead of decoding the old tape originally encoded at fixed XY. New G uses seed wrist and same pattern at failure. Preserve original MP 3-second tail and gates, add same-substep, terminal and strict local-arm checks. Fall stop nonfoot floor .1 N rather than 1 N. No causal comparison against legacy tape."
        ],
    )
    if rows[0]["pitch"] != 20:
        require(
            profile["physics"]["acceptance_thresholds"]
            == record["physics"]["acceptance_thresholds"],
            "pitch gates",
        )
        record["purpose"].update(
            baseline_paths=[str(comparison)],
            planned_changes=[
                rows[0]["reference"]
                + " All other reference channels, hands, timing, initialization, physics, acceptance, G and budgets unchanged. Re-encode online and re-project each failed full action."
            ],
        )
        if rows[0]["elbow"]:
            record["purpose"]["hypothesis"] = (
                "A positive right elbow correction may reduce the measured negative right elbow error without losing sustained grip."
            )
    record["budget"].update(
        attempts_per_case="one at certified XY then up to 10 G and independent plus export verification",
        recovery_attempts=10,
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "mp_can.build, original calibrated pose, no online IK, no original full-body tokens, measured mode0, projection from newly measured wrist."
    )
    record["metrics"]["endpoint_error_definition"] = (
        "Native MP lift >=18 mm at original final tick, 2 s sustained hand-only lift >=20 mm; source timestamp-aligned deformation. See can_audit and settle."
    )


def fidelity(m, ref, x):
    from tools.precision import aggregate, features, flags

    n = len(ref["pose"])
    scores = aggregate(features(m, ref["pose"], ref["measured"], x[65 : 65 + n]))
    return dict(metrics=scores, flags=flags(scores))
