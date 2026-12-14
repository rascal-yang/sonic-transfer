"""Post-lift correction from a certified simulation's bottle-axis and height error."""

import numpy as np, mujoco as mj
from scipy.spatial.transform import Rotation, Slerp
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from sonic_transfer.common import ROOT, BODY, indices, norm, digest, require, sha, read, rot, save
from sonic_transfer.source import model
from grail_rescue import build as stance
from clearance import profile

BASE = ROOT / "experiments/2026-12/14/20261214_0436_humano_replay"


def parent(key):
    require(key and Path(key).name == key, "key")
    path = BASE / "cases" / f"grail_{key}-edge"
    done = read(path / "done.json")
    audit = read(BASE / "execution_audit.json")
    require(
        audit["passed"] and audit["cases"][path.name] == done and done["selected"], "no baseline"
    )
    return path / done["selected"]


def correction(p, m, row, b, gain, delay=0):
    proof = read(p / "replay.json")
    with np.load(p / "frames.npz") as f:
        x = f["qpos"]
    require(
        proof["certified"]
        and all(proof["matched"].values())
        and proof["final_opposed"] == 50
        and digest(x) == proof["trace_sha"]
        and len(x) == len(b),
        "parent state",
    )
    require(gain in (70, 100), "pose gain")
    with np.load(row["grail_data"]) as z:
        ts = 65 + 2 * np.arange(len(z["obj"]))
        t = np.clip(np.arange(len(x)), ts.min(), ts.max())
        axis = Slerp(ts, Rotation.from_quat(z["quat"]))(t).as_matrix()[:, :, 2]
        height = np.interp(t, ts, z["obj"][:, 2])
    idx = m.joint("payload_free").qposadr[0]
    obj = x[:, idx : idx + 7]
    observed = rot(obj[:, 3:]).as_matrix()[:, :, 2]
    start = int(np.flatnonzero(obj[:, 2] - obj[0, 2] > 0.045)[0])
    require(delay in (0, 46), "delay")
    start += delay
    require(start > row["closure"] + 65 and start + 50 < ts[-1], "lift onset")
    phase = profile(
        len(x), [(0, 0), (start, 0), (start + 50, gain * 0.01), (len(x) - 1, gain * 0.01)]
    )
    cross = np.cross(observed, axis)
    angle = np.arctan2(norm(cross), np.sum(observed * axis, axis=1))
    require(angle[start:].max() < np.pi / 2, "axis ambiguity")
    omega = cross * np.minimum(angle, 0.45)[:, None] / np.maximum(norm(cross)[:, None], 1e-12)
    omega = gaussian_filter1d(omega, 6, axis=0) * phase[:, None]
    lift = gaussian_filter1d(np.clip(height - obj[:, 2], -0.05, 0.05), 6) * phase
    out = b.copy()
    ids = indices(m, BODY)
    arm = ids[-7:]
    low, high = m.jnt_range[m.dof_jntid[arm - 1]].T
    d = mj.MjData(m)
    w = m.body("right_wrist_yaw_link").id
    jp, jr = np.zeros((2, 3, m.nv))
    error = []
    for i in np.flatnonzero(phase):
        d.qpos[:] = x[i]
        mj.mj_kinematics(m, d)
        lever = obj[i, :3] - d.xpos[w]
        d.qpos[:7] = b[i, :7]
        d.qpos[ids] = b[i, 7:]
        init = d.qpos[arm].copy()
        mj.mj_kinematics(m, d)
        twist = Rotation.from_rotvec(omega[i]).as_matrix()
        aim = twist @ d.xmat[w].reshape(3, 3)
        target = d.xpos[w] + lever - twist @ lever + [0, 0, lift[i]]
        for j in range(13):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            dp = target - d.xpos[w]
            dr = Rotation.from_matrix(aim @ d.xmat[w].reshape(3, 3).T).as_rotvec()
            if j == 12:
                break
            mj.mj_jacBody(m, d, jp, jr, w)
            J = np.vstack((jp, 0.14 * jr))[:, arm - 1]
            dq = np.linalg.solve(
                J.T @ J + 0.0015 * np.eye(7),
                J.T @ np.r_[dp, 0.14 * dr] - 0.00055 * (d.qpos[arm] - init),
            )
            d.qpos[arm] = np.clip(
                d.qpos[arm] + np.clip(dq, -0.12, 0.12),
                np.maximum(low, init - 0.40),
                np.minimum(high, init + 0.40),
            )
        error.append([norm(dp), norm(dr)])
        out[i, -7:] = d.qpos[arm]
    require(
        np.isfinite(out).all() and np.array_equal(out[: start + 1], b[: start + 1]),
        "correction window",
    )
    return out, dict(
        start=start,
        source_stop=int(ts[-1]) + 1,
        peak_position_residual_m=np.max(error, axis=0)[0],
        peak_rotation_residual_rad=np.max(error, axis=0)[1],
        peak_joint_change_rad=np.max(abs(out - b)),
        peak_twist_rad=norm(omega).max(),
        peak_lift_m=abs(lift).max(),
        gain=gain,
        parent=str(p),
    )


def build(out, key, gain, delay=0):
    p = parent(key)
    r, q, b, h = stance(out, key, "edge")
    b, info = correction(p, model(out), r, b, gain, delay)
    save(out / "ik.json", info)
    r.update(
        pose_gain=gain,
        change="bottle_pose",
        prediction="After secure lift compensate the measured held-axis and height errors by one smoothed wrist transform. Check end pose, hand force and arm deformation.",
        pose_parent=str(p),
    )
    r["reference"] += (
        f" Offline right arm DLS IK only after parent first lift >45 mm, 50 tick cubic onset, pose compensation gain {gain / 100}."
    )
    return r, q, b, h


def paired(out, key, gain):
    r, q, b, h = build(out, key, gain)
    p = parent(key)
    r["matched_position"] = read(p / "plan.json")["offset"]
    return r, q, b, h


def delayed(out, key):
    r, q, b, h = build(out, key, 70, 46)
    r["matched_position"] = read(parent(key) / "plan.json")["offset"]
    r["preview_delay"] = 46
    r["reference"] += " Delay the onset by 46 frames to account for encoder preview."
    return r, q, b, h


def check_prefix(case, row, r):
    p = Path(row["pose_parent"])
    n = read(case / "ik.json")["start"] - row["preview_delay"]
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
        require(
            digest(x) == read(p / "replay.json")["trace_sha"]
            and np.array_equal(x[: n + 1], r["qpos"][: n + 1]),
            "paired trajectory changed before lift",
        )
    with np.load(p / "commands.npz") as z:
        tape = z["tokens"]
        require(
            digest(tape) == read(p / "replay.json")["token_sha"]
            and np.array_equal(tape[:n], r["token_state"][:n]),
            "prelift token mismatch",
        )
    save(
        case / "prefix_audit.json",
        dict(
            identical_tokens_through=n - 1,
            identical_states_through=n,
            direct_source_token_reuse=0,
            method="generated independently, compared after execution",
        ),
    )


def freeze(folder, record, files):
    old = read(BASE / "experiment.json")
    hashes = read(BASE / "hashes.json")
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "contract drift")
    require(
        all(old[k] == record[k] for k in ("budget", "control", "runtime"))
        and all(
            old["physics"][k] == record["physics"][k]
            for k in (
                "pd_parameters",
                "safety_gates",
                "acceptance_thresholds",
                "action_permissions",
            )
        ),
        "parent controls",
    )
    files.extend(
        BASE / f
        for f in (
            "experiment.json",
            "contract.sha256",
            "runtime.json",
            "hashes.json",
            "execution_audit.json",
            "physics.json",
        )
    )
    for r in record["cases"]:
        p = parent(r["source_key"])
        prior = read(p.parent / "profile.json")
        cur = folder / "cases" / r["name"]
        for f in (
            BASE / "physics.json",
            Path(prior["grail_data"]),
            Path(prior["raw"]),
            *[
                p.parent / k
                for k in (
                    "profile.json",
                    "scene.xml",
                    "input.npz",
                    "reference.npz",
                    "static_contact.json",
                )
            ],
        ):
            require(sha(f) == hashes[str(f)], "parent input")
            files.append(f)
        files.extend([p.parent / "done.json", p / "replay.json", p / "frames.npz", p / "plan.json"])
        require(
            sha(cur / "scene.xml") == sha(p.parent / "scene.xml")
            and read(folder / "physics.json")[cur.name]
            == read(BASE / "physics.json")[p.parent.name],
            "physics",
        )
        require(
            all(
                r[k] == prior[k]
                for k in (
                    "raw_sha",
                    "initial_sha",
                    "hand_sha",
                    "source",
                    "task",
                    "lane",
                    "side",
                    "closure",
                    "roll_prep",
                    "start_y",
                    "bend",
                    "ramp_ticks",
                    "closure_gain",
                    "prefix",
                    "tail",
                    "ticks",
                    "source_token_copy",
                    "source_token_mix",
                    "source_end_z",
                )
            )
            and np.array_equal(r["source_end_axis"], prior["source_end_axis"]),
            "input drift",
        )
        with (
            np.load(p.parent / "input.npz") as z,
            np.load(cur / "reference.npz") as ref,
            np.load(p.parent / "reference.npz") as orig,
        ):
            b, info = correction(
                p, model(cur), prior, z["body"], r["pose_gain"], r.get("preview_delay", 0)
            )
            require(
                digest(b) == r["body_sha"]
                and info == read(cur / "ik.json")
                and all(np.array_equal(ref[k], orig[k]) for k in orig.files),
                "IK drift",
            )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="A phase-aligned object-pose correction should reduce bottle-axis and height deviations while keeping physical acceptance and preserving source pose fidelity.",
        planned_changes=[
            "Only the seven right-arm reference angles after the certified parent's first lift >4.5cm. DLS about the bottle centre with phase-aligned axis and height residual, capped .45rad and .05m before gain, sigma 6 and 50 tick ramp, max .4rad per joint. No source action tokens. Redo fixed-XY execution and G from this new action. Compare only identical bottle placement where available. Additional precision screen is offline, no admission changes to physics."
        ],
    )
    record["control"]["stage_interfaces"][0].update(
        ik_used=True,
        target_source="Offline DLS modifies post-lift reference only. Runtime mode0 measured orientation. No IK fallback.",
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_pose.correction, certified parent state and 25 Hz ground truth pose, source accessible. New encoded controls. No prompt."
    )

    if any("matched_position" in r for r in record["cases"]):
        require(
            len({(r["source_key"], r["pose_gain"]) for r in record["cases"]})
            == len(record["cases"]),
            "duplicate paired branch",
        )
        for r in record["cases"]:
            p = parent(r["source_key"])
            require(
                r["matched_position"] == read(p / "plan.json")["offset"]
                and np.linalg.norm(r["matched_position"]) > 0,
                "parent XY",
            )
        record["budget"].update(
            attempts_per_case="1 direct encoder + 1 paired fixed tape replay at parent's accepted XY + up to 13 G if still failing, independent and export replay separate",
            recovery_attempts=14,
        )
        record["purpose"]["planned_changes"].append(
            "Paired evaluation of gains 0.70 and 1.00 on exactly the 0436 accepted XY per source. Compare these try01 cases to their certified 0436 controls, not separately optimized trials. One extra fixed XY test before G. Re-encode to obtain matching direct tape plus motion on the original layout. No original demonstration tokens."
        )

    if any(r.get("preview_delay") for r in record["cases"]):
        control = ROOT / "experiments/2026-12/14/20261214_0443_humano_replay"
        old = read(control / "experiment.json")
        hashes = read(control / "hashes.json")
        for name, h in read(control / "contract.sha256").items():
            require(sha(control / name) == h, "paired contract")
        files.extend(
            control / x
            for x in (
                "contract.sha256",
                "experiment.json",
                "hashes.json",
                "execution_audit.json",
                "physics.json",
            )
        )
        require(
            read(control / "execution_audit.json")["passed"]
            and all(old[k] == record[k] for k in ("budget", "control", "runtime"))
            and old["physics"]["acceptance_thresholds"]
            == record["physics"]["acceptance_thresholds"],
            "paired controls",
        )
        for row in record["cases"]:
            c = control / "cases" / ("grail_" + row["source_key"] + "-paired70")
            parent_case = Path(row["pose_parent"])
            for f in (
                c / "profile.json",
                c / "input.npz",
                c / "scene.xml",
                c / "ik.json",
                control / "physics.json",
            ):
                require(sha(f) == hashes[str(f)], "paired input")
                files.append(f)
            files.extend([parent_case / "commands.npz", c / "try01/replay.json"])
            x = read(c / "profile.json")
            require(
                row["preview_delay"] == 46
                and all(
                    row[k] == x[k]
                    for k in (
                        "initial_sha",
                        "hand_sha",
                        "pose_gain",
                        "pose_parent",
                        "matched_position",
                        "raw_sha",
                    )
                ),
                "paired setting",
            )
            require(
                read(control / "physics.json")[c.name]
                == read(folder / "physics.json")[row["name"]],
                "physics",
            )
            with np.load(parent_case.parent / "input.npz") as z:
                original, _ = correction(parent_case, model(c), x, z["body"], 70)
                require(
                    digest(original) == x["body_sha"], "failed to reproduce original correction"
                )
        record["purpose"].update(
            baseline_paths=[str(control)],
            hypothesis="Delaying the correction ramp by 46 ticks isolates the lift from mode0 preview. Check exact agreement through first 45 mm lift against the uncorrected 0436 executed trajectory.",
            planned_changes=[
                "Compared with 0443 paired70, change only the start of the 50-tick IK ramp by +46 frames. Use same 0436 parent, pose error targets, 0.70 gain, source reference, initial state, hand, co-located try01 then G on failure. Compare parent commands after execution only. No copying."
            ],
        )
