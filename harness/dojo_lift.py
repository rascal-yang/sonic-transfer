"""Matched Dojo lift transfers and sparse contact diagnostics. No changes to the task gates."""

import json
import numpy as np
from sonic_transfer.common import ROOT, read, require, sha, digest
from tools.washer import recover

day = ROOT / "experiments/2026-12/13"
anchors = {"O03": day / "20261213_2021_humano_replay", "H01": day / "20261213_1958_humano_replay"}


def hands(code, cmd, state):
    require(code in anchors, "unknown lift")
    out = recover(cmd, state)
    if code == "H01":
        out[65:-35, :7] = 0.5 * (state[:, :7] + cmd[65:-35, :7])
    return out


def squeeze(cmd, closure, amount):
    require(abs(amount) in (30, 60, 100), "thumb gain")
    start = 65 + closure + 30
    require(
        start + 16 < len(cmd) - 35 and abs(cmd[-1, 8] + 0.7) < 0.02, "one marker closure required"
    )
    t = np.clip((np.arange(len(cmd)) - start) / 16, 0, 1)
    u = (amount / 100) * t * t * (3 - 2 * t)
    out = cmd.copy()
    out[:, 8] += u * (cmd[-1, 8] - cmd[:, 8])
    return out


def hold(cmd, closure, delay):
    start = 65 + closure + delay
    require(delay in (35, 45, 55) and start < len(cmd) - 35, "hold timing")
    out = cmd.copy()
    out[start:, 7:] = cmd[start, 7:]
    return out


def check_new_lifts(folder, record, files):
    rows = [r for r in record["cases"] if r.get("code") in anchors and not r.get("lift_recovery")]
    if not rows:
        return
    physics = read(folder / "physics.json")
    for r in rows:
        parent = anchors[r["code"]]
        key = "dojo_" + r["code"] + "-0"
        original = parent / "cases" / key
        for name, h in read(parent / "contract.sha256").items():
            require(sha(parent / name) == h, "anchor")
        hashes = read(parent / "hashes.json")
        for name in [original / "scene.xml", original / "profile.json", parent / "physics.json"]:
            require(sha(name) == hashes[str(name)], "invalid asset")
            files.append(name)
        files.extend(
            parent / n
            for n in ("experiment.json", "contract.sha256", "hashes.json", "execution_audit.json")
        )
        base = read(parent / "experiment.json")
        prev = read(original / "profile.json")
        require(
            read(parent / "execution_audit.json")["passed"]
            and base["control"] == record["control"]
            and base["budget"] == record["budget"]
            and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
            and base["physics"]["pd_parameters"]
            == json.loads(
                json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())
            )
            and all(
                record["physics"]["acceptance_thresholds"][k] == v
                for k, v in base["physics"]["acceptance_thresholds"].items()
            )
            and all(
                prev[k] == r[k]
                for k in (
                    "source",
                    "instruction",
                    "revision",
                    "runtime_task",
                    "initial_sha",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and physics[r["name"]] == read(parent / "physics.json")[key]
            and sha(folder / "cases" / r["name"] / "scene.xml") == sha(original / "scene.xml"),
            "unmatched lift source",
        )
        if str(parent) not in record["purpose"]["baseline_paths"]:
            record["purpose"]["baseline_paths"].append(str(parent))
    record["purpose"]["planned_changes"].append(
        "Dojo H01 and O03 coverage changes only episode and dependent references, time, hands and measured G offsets "
        "relative to the code-specific episode 0. Same local physics, initial state, finger API and timing, budget, "
        "observed pose reconstruction, no H50. H01 uses estimated spawn (7.13,4.32), not the authored start. "
        "G shifts only robot XY for carton, only marker XY for pen. No inference about task-level population success."
    )


def matched(folder, record, files):
    if any("approach_table" in r or "wrist_relief" in r for r in record["cases"]):
        from carton_approach import check

        return check(folder, record, files)
    if any("tilt_search" in r for r in record["cases"]):
        from carton_support import check_tilt

        return check_tilt(folder, record, files)
    if any("support_search" in r or "arm_phase" in r for r in record["cases"]):
        from carton_support import check

        return check(folder, record, files)
    if any("elbow_cm" in r or "reach_cm" in r for r in record["cases"]):
        from carton_elbow import match

        return match(folder, record, files)
    if any(r.get("carton_transfer") and not r.get("placement_branch") for r in record["cases"]):
        from carton_transfer import match_transfer

        return match_transfer(folder, record, files)
    if any(r.get("carton_spacing") and not r.get("placement_branch") for r in record["cases"]):
        from carton_transfer import check

        return check(folder, record, files)
    if any(r.get("placement_branch") for r in record["cases"]):
        from placement_refine import check

        return check(folder, record, files)
    if any("resume_marker" in r for r in record["cases"]):
        from tools.marker_resume import check as marker_suffix

        return marker_suffix(folder, record, files)
    if any("contact_parent" in r for r in record["cases"]):
        from marker_contact import check as check_contact

        return check_contact(folder, record, files)
    if any("marker_height" in r for r in record["cases"]):
        from marker_height import check as check_height

        return check_height(folder, record, files)
    if any(r.get("marker_transfer") for r in record["cases"]):
        from marker_transfer import check

        return check(folder, record, files)
    check_new_lifts(folder, record, files)
    rows = [r for r in record["cases"] if r.get("lift_recovery")]
    if not rows:
        return
    require(len(rows) == len(record["cases"]), "separate finger ablation")
    latch = any("hold_delay" in r for r in rows)
    require(all(("hold_delay" in r) == latch for r in rows), "mixed hold")
    if any("rise_cm" in r for r in rows):
        from tools.lift_ik import check

        return check(folder, [r for r in rows if "rise_cm" in r], record, files)
    inward = any("inward_cm" in r for r in rows)
    require(all(("inward_cm" in r) == inward for r in rows), "one wrist correction factor")
    thumb = any("squeeze" in r for r in rows)
    require(all(("squeeze" in r) == thumb for r in rows), "one lift factor")
    phys = read(folder / "physics.json")
    for row in rows:
        parent = anchors[row["code"]]
        key = row["name"].removesuffix("-h50")
        if row["code"] == "H01" and row["episode"] in (7, 11, 14):
            parent = ROOT / "experiments/2026-12/14/20261214_0036_humano_replay"
        if inward:
            from tools.carton_ik import base_dir, narrow
            from sonic_transfer.source import model

            parent = base_dir
            key = row["name"].split("-in")[0] + "-h50"
        if thumb or latch:
            parent = ROOT / "experiments/2026-12/14/20261214_0027_humano_replay"
            key = row["name"].split("-thumb")[0].split("-hold")[0] + "-h50"
            require(row["code"] == "O03", "marker scope")
        old = parent / "cases" / key
        new = folder / "cases" / row["name"]
        for file, h in read(parent / "contract.sha256").items():
            require(sha(parent / file) == h, "contract")
        frozen = read(parent / "hashes.json")
        for file in [
            parent / "physics.json",
            *[old / v for v in ("scene.xml", "profile.json", "reference.npz", "input.npz")],
        ]:
            require(sha(file) == frozen[str(file)], "baseline drift")
            files.append(file)
        files.extend(
            parent / k
            for k in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
        )
        prior = read(parent / "experiment.json")
        require(
            read(parent / "execution_audit.json")["passed"]
            and prior["control"] == record["control"]
            and prior["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
            and prior["budget"] == record["budget"]
            and phys[row["name"]] == read(parent / "physics.json")[key]
            and sha(old / "scene.xml") == sha(new / "scene.xml")
            and prior["physics"]["pd_parameters"]
            == json.loads(
                json.dumps(record["physics"]["pd_parameters"], default=lambda v: v.tolist())
            ),
            "controller, budget or scene mismatch",
        )
        for k, v in prior["physics"]["acceptance_thresholds"].items():
            require(record["physics"]["acceptance_thresholds"][k] == v, "gate drift")
        meta = read(old / "profile.json")
        require(
            all(
                meta[k] == row[k] or (inward and k == "body_sha")
                for k in (
                    "code",
                    "episode",
                    "raw_sha",
                    "initial_sha",
                    "body_sha",
                    "task",
                    "prefix",
                    "tail",
                    "revision",
                    "ticks",
                )
            )
            and row.get("closure") == meta.get("closure"),
            "reference mismatch",
        )
        with (
            np.load(old / "input.npz") as base,
            np.load(old / "reference.npz") as ref,
            np.load(new / "reference.npz") as other,
        ):
            if inward:
                expected, _ = narrow(model(new), base["body"], base["hands"], row["inward_cm"])
                require(
                    digest(expected) == row["body_sha"] != meta["body_sha"]
                    and row["hand_sha"] == meta["hand_sha"]
                    and all(np.array_equal(ref[k], other[k]) for k in ref),
                    "carton comparison",
                )
                if str(parent) not in record["purpose"]["baseline_paths"]:
                    record["purpose"]["baseline_paths"].append(str(parent))
                continue
            require(
                all(np.array_equal(ref[k], other[k]) for k in ref)
                and digest(
                    squeeze(base["hands"], row["closure"], row["squeeze"])
                    if thumb
                    else hold(base["hands"], row["closure"], row["hold_delay"])
                    if latch
                    else hands(row["code"], base["hands"], ref["measured"])
                )
                == row["hand_sha"]
                != meta["hand_sha"],
                "hand change",
            )
        if str(parent) not in record["purpose"]["baseline_paths"]:
            record["purpose"]["baseline_paths"].append(str(parent))
    record["purpose"]["planned_changes"] = [
        "H50 only. Apply the same 1:1 target and measured-finger blend as 20261214_0016 in the aligned source window, "
        "right hand O03 vs 20261213_2021, both hands H01 vs 20261213_1958 (episode 0) or 20261214_0036 (7, 11, 14). Same raw episode, body, hand timing, "
        "original closure cue, warmup and hold. Fresh measured quaternion mode0 then fixed decoder tape and hands. "
        "G re-estimates XY from this measured motion. Marker moves, carton stationary with robot XY adjustment. "
        "All gates and budgets retained. Diagnostics only for digit and bilateral force counts. "
        "Cross-task transfer test on the specified Dojo lift inputs, not conditioned on prior task success."
    ]
    if thumb:
        record["purpose"]["planned_changes"] = [
            "Relative to 20261214_0027 H50, only change right thumb_1 flexion by a signed fraction toward (+) or away from (-) its "
            "original terminal command using a smooth ramp from source closure+30 to +46 ticks. "
            "Fixed timing based on historical opposition. No feedback or local overrides. "
            "After each new direct control, G keeps the tape and fingers fixed and only changes marker XY. "
            "Same true initial certification, physical and quality gates. No claim about success on other sources."
        ]
    if latch:
        record["purpose"]["planned_changes"] = [
            "Relative to 20261214_0027 H50 change only when to stop closing the right fingers. "
            "Hold all seven targets at the chosen post-cue tick through the terminal hold. "
            "Based on transient three-digit contact, do not apply any additional thumb adjustment. "
            "New mode0 tape followed by fixed tape and hands for G marker XY, same settings, quality and true-initial certification."
        ]
    if inward:
        record["purpose"]["planned_changes"] = [
            "Against corresponding H01 H50 from 20261214_0040, only inward wrist separation using offline IK. Original orientation target, clock, finger commands, source gates and budgets unchanged. Regenerate G from actual fingers, move only robot XY and keep the new tape fixed per case."
        ]
        record["control"]["stage_interfaces"][0].update(
            ik_used=True,
            target_source="Offline bilateral IK wrist compression on source posture, mode0 measured quaternion. No manual motor override.",
        )
        record["metrics"]["endpoint_error_definition"] = (
            "Static IK residuals in profile. Dynamic tracking vs commanded joints and unmodified source, carton physical criteria unchanged."
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "tools/carton_ik.py, clearance.py, no prompt"
        )
        return
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "adapters.py + dojo_lift.py with tools/washer.py, no prompt"
    )


def evidence(row, sides, x, m, force):
    contact = np.array(sides).reshape(-1, 4, 6)
    left, right = (contact[:, :, i] > 0.1 for i in range(2))
    bilateral = left & right
    digits = contact[:, :, 2:5] > 0.1
    opposed = digits[:, :, 0] & digits[:, :, 1:].any(2)

    def event(mask):
        idx = np.flatnonzero(mask.any(1))
        return dict(
            ticks=len(idx),
            first=int(idx[0]) if len(idx) else None,
            last=int(idx[-1]) if len(idx) else None,
        )

    j = m.joint(row["target"] + "_free").qposadr[0]
    q = x[:, j : j + 3]
    samples = []
    if row["task"] == "carton":
        import mujoco as mj

        d = mj.MjData(m)
        wrists = [m.body(s + "_wrist_yaw_link").id for s in ("left", "right")]
        for i in range(max(65, len(x) - 300), len(x), 15):
            d.qpos[:] = x[i]
            mj.mj_kinematics(m, d)
            r = d.xmat[m.body(row["target"]).id].reshape(3, 3)
            samples.append(
                dict(
                    tick=i,
                    wrist_local_m=(d.xpos[wrists] - q[i]) @ r,
                    box_xyz=q[i],
                    up_cos=r[2, 2],
                    normal_N=contact[i - 1, :, :2].max(0),
                    external_N=force[4 * i - 4 : 4 * i, 1].max(),
                )
            )
    if row["task"] == "marker":
        import mujoco as mj

        d = mj.MjData(m)
        wrist = m.body("right_wrist_yaw_link").id
        for i in range(row["closure"] + 65 + 24, len(x), 15):
            d.qpos[:] = x[i]
            mj.mj_kinematics(m, d)
            axis = d.xmat[m.body(row["target"]).id].reshape(3, 3)[:, 0]
            r = d.xmat[wrist].reshape(3, 3)
            samples.append(
                dict(
                    tick=i,
                    wrist_to_marker=r.T @ (q[i] - d.xpos[wrist]),
                    axis_local=r.T @ axis,
                    marker_z=q[i, 2],
                    digit_force=contact[i - 1, :, 2:5].max(0),
                    table_N=contact[i - 1, :, 5].max(),
                )
            )
    return dict(
        relative_samples=samples,
        left=event(left),
        right=event(right),
        opposition=event(opposed),
        bilateral=event(bilateral),
        digit_peaks_N=contact[:, :, 2:5].max((0, 1)),
        terminal_xyz=q[-1],
        max_planar_shift_m=np.linalg.norm(q[:, :2] - q[0, :2], axis=1).max(),
        peak_grip_tick=int(np.argmax(force[:, 0]) // 4),
    )
