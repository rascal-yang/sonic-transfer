"""Freeze a heterogeneous HUMANO batch, then certify only complete, unwarped tasks."""

import sys, subprocess, datetime, time, traceback, platform, shutil, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
import pyarrow.parquet as pq
from humano.mt.sonic.policy_parameters import kds, kps
from sonic_transfer.common import (
    BODY,
    HAND,
    CONFIG,
    NET,
    ROOT,
    TZ,
    R,
    read,
    save,
    sha,
    digest,
    now,
    require,
    indices,
)
from sonic_transfer.quality import LIMITS
from sonic_transfer.source import model
from sonic_transfer.records import CAP, CHECK, FIXTURE, PACKAGE, SKILLS, WRAPPER
from sonic_transfer.simulation import robot_overlap
from contact_review import preflight
import admission
from campaign import verify_contract, interface, MATCH
from sources import DAY, HERE as MULTI, T
from adapters import HERE, cases, landmarks
from dynamics import simulate
from gates import shape, DEFORMATION

BASE = DAY / "20261213_1651_multi_sonic_humano"


def new_folder():
    stamp = datetime.datetime.now(TZ)
    parent = ROOT / "experiments" / stamp.strftime("%Y-%m/%d")
    parent.mkdir(parents=True, exist_ok=True)
    name = stamp.strftime("%Y%m%d_%H%M_humano_replay")
    for i in range(1, 1000):
        folder = parent / (name if i == 1 else name + f"_{i:02}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(name)


def freeze(folder, ids):
    created = now()
    record = read(CAP / "docs/experiment-record.template.json")
    subprocess.run(
        [str(WRAPPER), str(CHECK), "--load-models", "--out", str(folder / "runtime.json")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    rt = read(folder / "runtime.json")
    base = read(BASE / "experiment.json")
    require(
        rt["passed"]
        and rt["sessions_loaded"]
        and rt["model_sha256"] == base["runtime"]["model_hashes"]
        and rt["versions"] == read(BASE / "runtime.json")["versions"]
        and rt["sonic_version"] == "1.0"
        and rt["actual_session_providers"]
        == {k: ["CPUExecutionProvider"] for k in rt["model_sha256"]},
        "runtime",
    )
    require(sha(R) == read(BASE / "hashes.json")[str(R)], "robot drift")
    record.update(
        experiment_id=folder.name, created_at=created, record_status="frozen_before_physics"
    )
    record["runtime"].update(
        actual_loaded_session_evidence="runtime.json",
        model_hashes=rt["model_sha256"],
        python_version=platform.python_version(),
        gear_sonic_package_version=rt["versions"]["gear_sonic"],
        render_device="EGL GPU0 offline only",
    )
    skill = Path.home() / ".codex/skills/grasp-prior-refinement/SKILL.md"
    prior_prompt = ROOT / "policy_memory/grasp_learning/prompts/human_prior_v7.md"
    files = [
        skill,
        prior_prompt,
        R,
        CONFIG,
        WRAPPER,
        CHECK,
        CAP / "runtime/humano-cpu.json",
        *SKILLS,
        *[NET / k for k in rt["model_sha256"]],
        BASE / "experiment.json",
        BASE / "runtime.json",
        T / "meta/info.json",
        T / "data/chunk-000/episode_000000.parquet",
    ]
    for p in [
        *PACKAGE.glob("*.py"),
        FIXTURE,
        *MULTI.glob("*.py"),
        *HERE.glob("*.py"),
        *[
            HERE / "tools" / (name + ".py")
            for name in [
                "real_evidence",
                "hiw_cal",
                "real_unpack",
                "real_views",
                "hiw_pose",
                "stereo",
                "planes",
                "real_geometry",
            ]
        ],
        HERE / "tools/washer.py",
        HERE / "tools/contact_quality.py",
        HERE / "tools/review_warehouse.py",
        HERE / "tools/carton_ik.py",
        HERE / "tools/continue_carton.py",
        HERE / "tools/carton_recovery.py",
        HERE / "tools/faucet_center.py",
        HERE / "tools/faucet_holdout.py",
        HERE / "tools/faucet_hand.py",
        HERE / "tools/faucet_approach.py",
        HERE / "tools/faucet_transfer.py",
        HERE / "tools/lift_ik.py",
        HERE / "tools/normalize_pickup.py",
        HERE / "tools/grail_samples.py",
        HERE / "tools/grail_shoulder.py",
        HERE / "tools/grail_clearance.py",
        CAP / "src/cap_sim/backends/native_sonic.py",
        HERE / "go",
        HERE / "flywheel",
        *(ROOT / "HUMANO/src/humano/mt").rglob("*.py"),
        ROOT / "HUMANO/src/humano/datasets/sonic_replay_export.py",
    ]:
        dest = folder / "snapshot" / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        files.extend([p, dest])
    physics = {}
    from efficiency import clock
    selection = cases(ids)
    if clock().get("bulk"):
        from tools.bulk_sources import build
        selection = [(ids[0].replace(":", "_", 1), build, (ids[0],))]
    for ep, func, args in selection:
        t = time.monotonic()
        case = folder / "cases" / ep
        case.mkdir(parents=True)
        row, q, body, h = func(case, *args)
        m = model(case)
        d = mj.MjData(m)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        require(
            m.nu == 43 and m.opt.timestep == 0.005 and not robot_overlap(m, d), "bad reset " + ep
        )
        ref = np.load(case / "reference.npz")
        require(
            np.isfinite(body).all()
            and np.isfinite(h).all()
            and body.shape == (len(h) + 1, 36)
            and h.shape == (len(h), 14)
            and ref["pose"].shape
            == (
                len(h) - (215 if row.get("lane") == "mp_can" else 100 + row.get("extra_hold", 0)),
                36,
            ),
            "commands",
        )
        if row.get("lane") == "hiw_stereo":
            from hiw_intake import inspect

            save(case / "static_contact.json", inspect(m, row, q, body, h))
        if row["task"] == "bottle":
            save(case / "static_contact.json", preflight(m, row, q, body, h))
            if not row.get("change"):
                row.update(
                    prediction="Small increases in closure amplitude may reduce measured late slip while keeping grip below 50N with the same start."
                    if row.get("start_y") and row["closure_gain"] != 0.75
                    else "Moving start away from table reduces leg strikes. Keep fingers and timing unchanged."
                    if row.get("start_y")
                    else "A smaller grip command with the same approach and finger timing can reduce excessive squeeze while retaining opposition. Check wrist-relative rotation of the bottle, peak digit force, terminal slip. No change to angular acceptance."
                )
            if row.get("grail_parent") and not row.get("change"):
                row["prediction"] = (
                    "Moving the stance away from table contact may prevent self collisions. Check identified impact pairs, upper body drift and grip."
                    if row["retry_cm"]
                    else "Near the grip-only failure, a small XY change may lower peak force while retaining opposition and source-aligned height and angle."
                )
        row.update(
            name=ep,
            initial=q,
            initial_sha=digest(q),
            body_sha=digest(body),
            hand_sha=digest(h),
            ticks=len(h),
            planning_s=time.monotonic() - t,
            raw_sha=sha(row["raw"]),
            prefix=65,
            tail=150 if row.get("lane") == "mp_can" else 35 + row.get("extra_hold", 0),
            source_token_copy=0,
            source_token_mix=0,
        )
        record["cases"].append(row)
        np.savez_compressed(case / "input.npz", initial=q, hands=h, body=body)
        save(case / "profile.json", row)
        files.extend([Path(row["raw"]), *map(Path, row.get("inputs", [])), *case.iterdir()])
        files.extend(
            Path(e.get("file")) for e in ET.parse(case / "scene.xml").iter("mesh") if e.get("file")
        )
        physics[ep] = {
            k: getattr(m, k).copy()
            for k in [
                "body_mass",
                "body_inertia",
                "geom_friction",
                "geom_solref",
                "dof_damping",
                "actuator_ctrlrange",
                "jnt_range",
            ]
        }
        physics[ep].update(
            dt=m.opt.timestep,
            gravity=m.opt.gravity.copy(),
            iterations=m.opt.iterations,
            integrator=int(m.opt.integrator),
        )
        print(ep, row["task"], len(h), flush=True)
    for entry in physics.values():
        for key, value in entry.items():
            if isinstance(value, np.ndarray) and not np.isfinite(value).all():
                require(not np.isnan(value).any(), "NaN")
                entry[key] = np.where(
                    np.isinf(value), np.where(value < 0, "-inf", "+inf"), value.astype(object)
                ).tolist()
    save(folder / "physics.json", physics)
    record["purpose"].update(
        hypothesis="External recorded poses can be retargeted and certified under HUMANO controls without severe deformation. No strategy generation claim.",
        baseline_paths=[str(BASE)],
        planned_changes=[
            "New source/scene and task gates per case, add source fidelity gates. Only payload XY for grasp or robot XY for articulation changes on retry. G: for GRAIL median measured-minus-reference wrist and digit displacement, for bin and marker median hand center over closure [-4,+10), then 1cm neighborhood, no support prescreen."
        ],
        invariants=[
            "G1 Dex3, SONIC 1.0 mode0, no original latent, PD, speed/force gates, fixed per-case commands during placement and certification"
        ],
        known_confounders=[
            "Reconstructed layouts and isolated object assets, approximate heading/position as labeled. Not benchmark scores or paired cross-task comparison."
        ],
    )
    record["physics"].update(base["physics"])
    pd = dict(names=BODY, kp=kps, kd=kds, hand=[1.5, 0.1])
    require(
        json.loads(json.dumps(pd, default=lambda x: x.tolist()))
        == base["physics"]["pd_parameters"],
        "PD",
    )
    record["physics"].update(
        action_permissions="PD and listed XY resets only",
        acceptance_source_and_hash={
            str(k): sha(k)
            for k in [
                HERE / "dynamics.py",
                HERE / "runner.py",
                HERE / "gates.py",
                PACKAGE / "quality.py",
            ]
        },
        acceptance_thresholds=dict(
            **LIMITS,
            source_p95=DEFORMATION,
            wrist_local_peak_m=0.30,
            marker="bottom of both collision boxes >=.03 m above desk, 25 ticks at end in right hand, no environmental support",
            washer="contact then >=.65rad last 1s, max .15rad/s",
            carton="bimanual contact >=45/50, clearance >=5cm last 50, vertical variation <5cm",
            bottle="right thumb and opposing digit hold, >=15cm for 50 ticks, within .65rad and .15m of recorded terminal axis and height throughout last 50, stable final 25",
            bin="contact lift >.045 with opposition >=15 ticks, carry >.35m under contact, release over bin, inside for final 20 ticks with <.025m motion, proxies excluded from primary training",
            cycle="<=.20 for 5 ticks and >=.8 last 15, separate contacts",
            end_speed=0.25,
            exact_replay=True,
        ),
    )
    require(
        all(base["physics"]["acceptance_thresholds"][k] == v for k, v in LIMITS.items()),
        "limits drift",
    )
    record["control"].update(
        stage_interfaces=[
            interface(
                "retarget",
                "mode0",
                "source measured joints, reconstructed pose + actual root quaternion",
            ),
            interface("placement", "decoder", "fixed generated tape, XY shift"),
            interface(
                "independent certification and serialized audit",
                "decoder",
                "generated tape, fresh init",
            ),
        ],
        actual_mode_log="cases/*/try*/result.json and replay.json",
    )
    record["pipeline"].update(
        entrypoint="harness/go runner.py " + " ".join(ids),
        ordered_steps=[
            "freeze",
            "mode0 direct",
            "contact XY placement on complete misses",
            "fresh process proof",
            "export and parquet re-execution for selected",
        ],
        source_snapshot_and_hashes="snapshot and hashes.json",
        git_commit_and_dirty_patch="full snapshots",
        skill_versions_and_hashes=[{str(p): sha(p)} for p in [*SKILLS, skill, prior_prompt]],
        planner_identity_and_prompt_hash="adapters.py, deterministic, no prompt",
        external_model_calls="none",
        original_actions_visible=True,
        feedback_and_reflection_rules="Source hand targets + posture observed, tokens only checked for byte matches after generation. Stop after first certificate, no fallback.",
        allowed_retry_changes=["XY per proposals() in frozen runner.py"],
    )
    record["budget"].update(
        attempts_per_case="1 direct + up to 13 placement + independent and export replay",
        recovery_attempts=13,
        simulation_seconds_per_attempt="ticks*.02",
        feedback_calls=0,
    )
    record["metrics"].update(base["metrics"])
    record["metrics"].update(
        target_definition="Given source pose vs pre-control states in source window for fidelity. Joint RMS per frame, wrist max of two pelvis-frame errors m, root geodesic rad, XY displacement m. Also post-control vs submitted references over full tape.",
        endpoint_error_definition="Task-specific final windows in gates.py and dynamics.py. No IK.",
    )
    if not clock().get("bulk") and any(r.get("lane") == "mp_can" for r in record["cases"]):
        from mp_can import freeze as freeze_can

        freeze_can(folder, record, files)
    if any(r["task"] == "soap" for r in record["cases"]):
        import soap

        rule = HERE / "soap.py"
        record["physics"]["acceptance_source_and_hash"][str(rule)] = sha(rule)
        record["physics"]["acceptance_thresholds"]["soap"] = dict(
            **soap.LIMITS,
            rule="Right finger manipulation before upright. Final one second continuously upright and stable at 50 Hz, base on bath countertop, released and no foreign support at 200 Hz. Require end hold, conservative adaptation of runtime H04.",
        )
        record["purpose"]["planned_changes"].append(
            "H05 exception to free object XY. Keep fallen bottle on original narrow support. Translate only robot XY by site minus measured median thumb/fingers midpoint at closure [-4,+10), 1 cm G stencil, fixed full generated tape."
        )
        from soap_refine import freeze as check_soap

        check_soap(folder, record, files)
        from tools.contact_quality import LIMITS as contact_limits

        record["pipeline"]["soap_contact_review"] = dict(
            limit_m=contact_limits["pickup_tangent_m"],
            source_sha256=sha(HERE / "tools/contact_quality.py"),
            scope="Every H05 variant. No final 50-state robot contact, observed counter motion within limit across all supports. Evaluate also on isolated release misses for diagnostics only.",
        )
    from dojo_lift import matched as match_lift

    if any(r["task"] == "basket" for r in record["cases"]):
        from retail import freeze as freeze_retail

        from tools.review_basket import LIMITS as basket_limits

        files.append(HERE / "tools/review_basket.py")
        record["pipeline"]["basket_publication"] = dict(
            limits=basket_limits,
            change="Additional whole-trajectory and terminal 50-tick tilt veto after 0542 visual review. Same physical and motion gates. New force timing diagnostics. Do not infer relative yield.",
        )
        freeze_retail(record, files)
        if any("smooth_arm" in r for r in record["cases"]):
            from tools.retail_smooth import check as smooth_check

            smooth_check(folder, record, files)
        if any("closure_blend" in r for r in record["cases"]):
            from retail_closure import check as check_closure

            check_closure(folder, record, files)
        elif any("transfer_rank" in r for r in record["cases"]):
            from retail_transfer import check as check_transfer

            check_transfer(folder, record, files)
        elif any("opening_ticks" in r for r in record["cases"]):
            from tools.retail_start import check as check_opening

            check_opening(folder, record, files)
    match_lift(folder, record, files)
    washers = [r for r in record["cases"] if r["task"] == "washer"]
    if washers:
        prior = DAY / "20261213_2017_humano_replay"
        anchor = prior / "cases/dojo_H04-7"
        for name, fingerprint in read(prior / "contract.sha256").items():
            require(sha(prior / name) == fingerprint, "washer anchor contract drift")
        frozen = read(prior / "hashes.json")
        for file in (prior / "physics.json", anchor / "scene.xml", anchor / "profile.json"):
            require(sha(file) == frozen[str(file)], "washer anchor drift")
            files.append(file)
        files.extend(prior / k for k in ("experiment.json", "contract.sha256", "hashes.json"))
        prior_record = read(prior / "experiment.json")
        spec = read(anchor / "profile.json")
        phys = read(prior / "physics.json")[anchor.name]
        current = read(folder / "physics.json")
        old_limits = prior_record["physics"]["acceptance_thresholds"]
        require(
            prior_record["runtime"]["model_hashes"] == rt["model_sha256"]
            and prior_record["physics"]["pd_parameters"] == base["physics"]["pd_parameters"]
            and prior_record["control"] == record["control"]
            and prior_record["budget"] == record["budget"]
            and all(
                old_limits[k] == record["physics"]["acceptance_thresholds"][k]
                for k in (
                    *LIMITS,
                    "source_p95",
                    "wrist_local_peak_m",
                    "washer",
                    "end_speed",
                    "exact_replay",
                )
            ),
            "washer controller or gate drift",
        )
        for row in washers:
            require(
                current[row["name"]] == phys
                and sha(folder / "cases" / row["name"] / "scene.xml") == sha(anchor / "scene.xml")
                and all(
                    row[k] == spec[k]
                    for k in (
                        "code",
                        "revision",
                        "runtime_task",
                        "instruction",
                        "initial_sha",
                        "prefix",
                        "tail",
                        "source_token_copy",
                        "source_token_mix",
                    )
                )
                and all(sha(path) == frozen[path] for path in row["inputs"]),
                "washer matched scene",
            )
        require(len({r["raw_sha"] for r in washers}) == len(washers), "duplicate washer")
        record["purpose"]["baseline_paths"].append(str(anchor))
        record["purpose"]["planned_changes"].append(
            "H04 cross-demonstration coverage. Change only source episode and dependent body, "
            "hand, duration and automatic XY proposals from measured fingers. "
            "Same authored spawn and door, decoder, controller, gates and per-case budget. "
            "Single shared procedure, no episode-specific tuning. No claim of policy learning."
        )
        record["purpose"]["invariants"].append(
            "H04 direct hand or wrist-yaw contact >0.1N for >=2 control ticks, first at tick >=65 "
            "and no later than crossing 0.65rad, initial closed, final 50 intervals >=0.65rad "
            "with speed <=0.15rad/s. Only robot start XY moves on retries, fixed generated tape."
        )
        if any("washer_blend" in row for row in washers):
            from tools.washer_refine import freeze as refine_washer

            refine_washer(folder, record, files)
        else:
            from tools.washer import matched

            matched(folder, record, files)
    stereo = [r for r in record["cases"] if r.get("lane") == "hiw_stereo"]
    if stereo:
        prior = DAY / "20261213_2004_humano_replay"
        files.extend([prior / "experiment.json", prior / "physics.json"])
        record["purpose"]["baseline_paths"].append(str(prior))
        record["purpose"]["planned_changes"].append(
            "HIW new source, calibrated head stereo, wrist feature fit and local table/bottle/circular bin model. Same bin task thresholds and Dex3 primitive, map left joint open and release separately. Proxy only. Within new scene compare closure gain only, placement reprojected after each original rollout."
        )
        record["physics"]["acceptance_thresholds"]["bin_geometry"] = (
            "HIW stereo only: full final 20 ticks with both finite cylinder envelopes inside 16 cm inner radius, above 18 mm, below 26 cm. Contact over opening after transport, release, stable position. Excluded from training."
        )
        if any(r.get("ik_plan") for r in stereo):
            record["control"]["stage_interfaces"][0].update(
                ik_used=True,
                target_source="Before execution only, offline wrist-height IK and leg IK where step_plan is present. No servo override. Measured orientation at encoding.",
            )
        if any("bin_align" in r for r in stereo):
            from hiw_align import freeze as check_alignment

            check_alignment(folder, record, files)
        elif any("release_delay" in r for r in stereo):
            from hiw_release import freeze as check_release

            check_release(folder, record, files)
        elif any("side_clearance_cm" in r for r in stereo):
            from hiw_clearance import freeze as check_gap

            check_gap(folder, record, files)
        elif any("pitch_relief" in r for r in stereo):
            from hiw_pitch import freeze as check_pitch

            check_pitch(folder, record, files)
        elif any("mobile" in r for r in stereo):
            from mobile import config

            require(
                len(stereo) == len(record["cases"]) and all("mobile" in r for r in stereo),
                "mixed controller cohort",
            )
            detour = "detour" in stereo[0]["mobile"]
            require(all(("detour" in r["mobile"]) == detour for r in stereo), "detour cohort")
            bend = "bend" in stereo[0]["mobile"]
            require(all(("bend" in r["mobile"]) == bend for r in stereo), "bend cohort")
            full = stereo[0]["mobile"].get("full", False)
            require(all(r["mobile"].get("full", False) == full for r in stereo), "mixed encoder")
            blend = "source_leg_ratio" in stereo[0]["mobile"]
            require(
                all(("source_leg_ratio" in r["mobile"]) == blend for r in stereo), "blend cohort"
            )
            prior = DAY / (
                "20261213_2219_humano_replay"
                if detour
                else "20261213_2217_humano_replay"
                if bend
                else "20261213_2212_humano_replay"
                if (blend or full)
                else "20261213_2130_humano_replay"
            )
            a = prior / (
                "cases/hiw_8-11-bend18-g78"
                if detour
                else "cases/hiw_8-11-full175-g78"
                if bend
                else "cases/hiw_8-11-mobile115-g78"
                if (blend or full)
                else "cases/hiw_8-11-lift-g78"
            )
            files.extend(
                [prior / "experiment.json", prior / "physics.json", prior / "execution_audit.json"]
                + [a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"]]
            )
            old = read(prior / "experiment.json")
            require(
                read(prior / "execution_audit.json")["passed"]
                and old["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"]
                and rt["model_sha256"] == old["runtime"]["model_hashes"],
                "mobile baseline",
            )
            record["purpose"]["baseline_paths"].append(str(prior))
            record["purpose"]["planned_changes"][-1] = (
                "Against 2130 lift g78, replace the post-grasp control interface at tick 270 only. Source, reference including offline wrist height correction, hands, timing, layout, G, physics and acceptance fixed. Within mode1 compare velocity feedback gain only. Reproject each full tape. No source tokens. Additional gait diagnostics only."
            )
            if blend:
                record["purpose"]["planned_changes"][-1] = (
                    "Against 2212 mobile115 g78, only interpolate mode1 planned leg angle and velocity observations towards original source leg reference by 35 or 60 percent. Original targets, gain, hand, G, mode schedule, physics and acceptance fixed. Additional per-joint summaries. No source token access."
                )
                require(
                    read(a / "profile.json")["mobile"] == config(1.15)
                    and read(a / "profile.json")["local_sha"] == stereo[0]["local_sha"],
                    "previous mobile config",
                )
            record["control"]["stage_interfaces"][0]["stage"] = "ticks 0..269 incl offline wrist IK"
            leg = interface(
                "from tick 270 to end",
                "mode1",
                "V2 velocity planner using actual root XY, heading from reference. FK wrist and torso targets in reference pelvis frame. Only offline height IK in input.",
                True,
            )
            leg.update(
                handoff_rule="Keep history, observe actual state, initialize plan from measured pose at tick 270, no return or fallback.",
                lower_body_interface="V2 PLAN on CPU; replan every 15 ticks; mode 1 velocity or 4 idle. Seed 17 + zero-based call index. 42 tick XY lookahead, cap .65 m/s. See per-case mobile config.",
                upper_body_interface="3-point pelvis-relative pose WXYZ plus unchanged Dex3 hand commands",
            )
            record["control"]["stage_interfaces"].insert(1, leg)
            record["pipeline"]["ordered_steps"][1] = "mode0 then mode1 online direct"
            if full:
                record["purpose"]["planned_changes"][-1] = (
                    "Paired with 2212 mobile115 and mobile175 g78 at each respective gain. Change only the post-270 encoder interface to mode0, retaining the online V2 planner. Use all ten planned orientation samples and joint reference for upper body instead of three-point targets. No change to physics, hands, source, scene, clock, G or motion gates."
                )
                leg.update(
                    mode="mode0",
                    target_source="10 planned root quaternions relative to measured root, V2 leg angles/velocity and submitted upper reference including offline wrist IK",
                    upper_body_interface="17 upper joints and velocities + unchanged Dex3 hand commands",
                )
                record["pipeline"]["ordered_steps"][1] = (
                    "mode0 direct with V2 planning after tick 269"
                )
            record["pipeline"]["planner_identity_and_prompt_hash"] = (
                "mobile.py and native_sonic.Sonic.plan_legs, no text prompt"
            )
            record["budget"].update(
                feedback_calls="51 PLAN calls per complete direct run, none during G or independent replay"
            )
            record["metrics"]["endpoint_error_definition"] = (
                "Measured root vs unmodified reference at pre-tick, source deformation as usual. Tracking body_rad after switch compares source postures incl height correction, not planned leg targets. No change to gates."
            )
            for r in stereo:
                b = folder / "cases" / r["name"]
                if detour:
                    require(
                        read(a / "profile.json")["mobile"]
                        == dict(config(1.75), full=True, bend=0.18)
                        and read(a / "profile.json")["local_sha"] == r["local_sha"],
                        "detour baseline",
                    )
                    record["purpose"]["planned_changes"][-1] = (
                        "Against 2219 bend18 only subtract the per-case mobile.detour distance in meters from world X of the velocity planner route. Smooth envelope ticks 495 to 615 and 850 to 931, fixed 42-tick preview. Preserve source, deformation targets, reference pose, hand commands, physics, bin, table, G and acceptance. Per-body impact diagnostics added."
                    )
                elif bend:
                    require(
                        read(a / "profile.json")["mobile"] == dict(config(1.75), full=True)
                        and read(a / "profile.json")["local_sha"] == r["local_sha"],
                        "bend pair",
                    )
                    record["purpose"]["planned_changes"][-1] = (
                        "Against 2217 full175 only change symmetric sagittal leg posture in the encoder input. Add knee flexion .18 or .30 rad, hip -.75 and ankle -.25 times knee offset, smooth ramp ticks 270..295 and clamp to robot bounds. Preserve planner, timing, hands, layouts, physics, G, quality, and original reference. Record extra containment diagnostics without changing acceptance."
                    )
                elif full:
                    a = prior / "cases" / r["name"].replace("full", "mobile")
                    files.extend(
                        a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"]
                    )
                    require(
                        read(a / "profile.json")["mobile"] == config(r["mobile"]["gain"])
                        and read(a / "profile.json")["local_sha"] == r["local_sha"],
                        "full pair",
                    )
                require(
                    r["mobile"]
                    == (
                        dict(config(1.15), source_leg_ratio=r["mobile"]["source_leg_ratio"])
                        if blend
                        else dict(config(1.75), full=True, bend=0.18, detour=r["mobile"]["detour"])
                        if detour
                        else dict(config(1.75), full=True, bend=r["mobile"]["bend"])
                        if bend
                        else dict(config(r["mobile"]["gain"]), full=True)
                        if full
                        else config(r["mobile"]["gain"])
                    )
                    and r["local_sha"] == stereo[0]["local_sha"]
                    and all(
                        sha(a / k) == sha(b / k)
                        for k in ["scene.xml", "reference.npz", "input.npz"]
                    )
                    and read(prior / "physics.json")[a.name]
                    == read(folder / "physics.json")[b.name],
                    "mobile scope",
                )
        step_batch = any(r["approach"] == "step" for r in stereo)
        if step_batch:
            from step_path import paired

            require(
                len(stereo) == len(record["cases"])
                and all(r["approach"] == "step" for r in stereo),
                "separate step conditions",
            )
            prior = DAY / "20261213_2130_humano_replay"
            a = prior / "cases/hiw_8-11-lift-g78"
            files.extend(
                [prior / "experiment.json", prior / "physics.json", prior / "execution_audit.json"]
                + [a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"]]
            )
            record["purpose"]["baseline_paths"].append(str(prior))
            record["purpose"]["planned_changes"][-1] = (
                "Against 2130 lift g78, change only the 12 leg reference angles. Alternate planted foot anchors from odometry during 298..665 and 773..941, 25 tick taper either end, 25 tick nominal step time. Compare 42 or 70 mm peak swing. Preserve arms and wrist IK, root, hands, clock, G, physics and gates. Additional diagnostics only. The old stage ik_used field omitted offline wrist IK, explicitly documented in its plan."
            )
            record["metrics"]["endpoint_error_definition"] = (
                "Mode0 tracking against submitted reference and deformation vs unmodified source. Static ankle errors m/rad. Gait diagnostic at pre-tick states: first ten consecutive XY errors >.1 or .2 m from tick 260 and minimum collision-sphere sole heights. No admission changes."
            )
            old = read(prior / "experiment.json")
            require(
                read(prior / "execution_audit.json")["passed"]
                and old["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"]
                and rt["model_sha256"] == old["runtime"]["model_hashes"],
                "step baseline",
            )
            z = np.load(a / "input.npz")
            for r in stereo:
                b = folder / "cases" / r["name"]
                y = np.load(b / "input.npz")
                require(
                    all(sha(a / k) == sha(b / k) for k in ["scene.xml", "reference.npz"])
                    and read(prior / "physics.json")[a.name]
                    == read(folder / "physics.json")[b.name],
                    "step physics",
                )
                expected, _ = paired(model(b), z["body"], r["step_plan"]["swing_height"])
                require(
                    all(np.array_equal(z[k], y[k]) for k in ["initial", "hands"])
                    and np.array_equal(expected, y["body"])
                    and np.array_equal(z["body"][:, 19:], expected[:, 19:])
                    and np.array_equal(z["body"][:, :7], expected[:, :7]),
                    "leg IK scope",
                )
        if any(r["approach"] == "withdraw" for r in stereo):
            from clearance import withdraw

            prior = DAY / "20261213_2130_humano_replay"
            files.extend([prior / "experiment.json", prior / "physics.json"])
            record["purpose"]["baseline_paths"].append(str(prior))
            record["purpose"]["planned_changes"][-1] = (
                "Paired with 2130 lift g78. Change only right arm reference at ticks 314 to 649 via clearance.withdraw. Rejoin at 650. No change to legs, left arm, timing, scene, hand controls, original pose thresholds or G."
            )
            record["metrics"]["endpoint_error_definition"] = (
                "Offline wrist height IK retained. Only measured mode0 execution against original pose for fidelity."
            )
            require(
                read(prior / "experiment.json")["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"],
                "gates drift",
            )
            a = prior / "cases/hiw_8-11-lift-g78"
            files.extend(a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"])
            for r in stereo:
                b = folder / "cases" / r["name"]
                require(
                    all(sha(a / k) == sha(b / k) for k in ["scene.xml", "reference.npz"]),
                    "withdraw assets",
                )
                z, y = np.load(a / "input.npz"), np.load(b / "input.npz")
                require(
                    all(np.array_equal(z[k], y[k]) for k in ["initial", "hands"])
                    and np.array_equal(withdraw(z["body"], 1.0), y["body"]),
                    "arm scope",
                )
        route_batch = any(r["approach"] == "route" for r in stereo)
        if route_batch:
            from sonic_transfer.common import PLAN

            prior = DAY / "20261213_2130_humano_replay"
            files.extend([prior / "experiment.json", prior / "physics.json"])
            record["purpose"]["baseline_paths"].append(str(prior))
            record["purpose"]["planned_changes"][-1] = (
                "Against 2130 lift g78 change only legs to .68 or 1.0 of same offline SONIC velocity-planned reference delta. 15-tick replan, 42-tick preview, 1.15 correction, speed cap .6. Torso, root, arms incl IK, hands, original fidelity gates, physics, G and timing fixed."
            )
            record["metrics"]["endpoint_error_definition"] = (
                "HIW: trajectory retargeting with offline planner modes 1 and 4 and retained 2130 wrist-height IK, measured mode0 body encoder, original pose gates."
            )
            record["control"]["leg_planning"] = (
                "Offline CPU PLAN before step zero only, no actual state or latent feedback. Seed 17+serial. Per-case route_audit captures provider, hash, endpoints, modes and seeds. Source tokens not accessed."
            )
            require(
                read(prior / "experiment.json")["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"],
                "gates drift",
            )
            a = prior / "cases/hiw_8-11-lift-g78"
            files.extend(a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"])
            common = folder / "cases" / stereo[0]["name"] / "planned_legs.npy"
            for r in stereo:
                b = folder / "cases" / r["name"]
                require(
                    r["route_audit"]["sha"] == rt["model_sha256"][PLAN]
                    and r["route_audit"]["provider"] == ["CPUExecutionProvider"]
                    and sha(common) == sha(b / "planned_legs.npy"),
                    "common leg plan",
                )
                require(
                    all(sha(a / k) == sha(b / k) for k in ["scene.xml", "reference.npz"]),
                    "route profile",
                )
                z, y = np.load(a / "input.npz"), np.load(b / "input.npz")
                expected = z["body"].copy()
                expected[:, 7:19] += r["route_mix"] * (np.load(common) - expected[:, 7:19])
                require(
                    all(np.array_equal(z[k], y[k]) for k in ["initial", "hands"])
                    and np.array_equal(expected, y["body"]),
                    "route scope",
                )
        swing_batch = any(r["approach"] == "swing" for r in stereo)
        if swing_batch:
            from clearance import swing

            prior = DAY / "20261213_2130_humano_replay"
            files.extend([prior / "experiment.json", prior / "physics.json"])
            record["purpose"]["baseline_paths"].append(str(prior))
            record["purpose"]["planned_changes"][-1] = (
                "Against 2130 lift g78, change only cyclic leg reference gain about Gaussian sigma 14 tick mean, taper 285 to 315 and 770 to 800. Keep arms, wrist height IK, hands, timing, source, layout, physics, acceptance, and G. Evaluate path against unmodified source."
            )
            record["metrics"]["endpoint_error_definition"] = (
                "HIW retains offline wrist-height IK. Only full-body SONIC execution. All deformation checks against original."
            )
            require(
                read(prior / "experiment.json")["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"],
                "gates drift",
            )
            a = prior / "cases/hiw_8-11-lift-g78"
            files.extend(a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"])
            for r in stereo:
                b = folder / "cases" / r["name"]
                require(
                    all(sha(a / k) == sha(b / k) for k in ["scene.xml", "reference.npz"]),
                    "swing profile",
                )
                z, y = np.load(a / "input.npz"), np.load(b / "input.npz")
                require(
                    all(np.array_equal(z[k], y[k]) for k in ["initial", "hands"])
                    and np.array_equal(
                        swing(model(b), z["body"], 285, 800, r["swing_gain"]), y["body"]
                    ),
                    "swing scope",
                )
        if any(r["approach"] == "lift" for r in stereo):
            prior = DAY / "20261213_2121_humano_replay"
            record["purpose"]["baseline_paths"].append(str(prior))
            files.extend([prior / "experiment.json", prior / "physics.json"])
            record["purpose"]["planned_changes"][-1] = (
                "Paired with 2121 clear at each gain. Only planned wrist height offsets via offline arm IK, preserving wrist orientation target and original source clock, recorded in ik_plan. No change to controller, legs, hand commands, scene, G or quality."
            )
            record["metrics"]["endpoint_error_definition"] = (
                "HIW: offline wrist-height reference IK, executed full-body SONIC only. Physical and deformation metrics vs unadjusted source."
            )
            require(
                read(prior / "experiment.json")["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"],
                "gates drift",
            )
            for r in stereo:
                a = prior / "cases" / r["name"].replace("-lift", "-clear")
                b = folder / "cases" / r["name"]
                files.extend(
                    a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"]
                )
                require(
                    all(sha(a / k) == sha(b / k) for k in ["scene.xml", "reference.npz"]),
                    "HIW scene",
                )
                z, y = np.load(a / "input.npz"), np.load(b / "input.npz")
                require(
                    all(np.array_equal(z[k], y[k]) for k in ["initial", "hands"])
                    and np.array_equal(z["body"][:, :22], y["body"][:, :22])
                    and not np.array_equal(z["body"], y["body"]),
                    "IK scope",
                )
        if any(r["approach"] == "clear" for r in stereo):
            prior = DAY / "20261213_2112_humano_replay"
            record["purpose"]["baseline_paths"].append(str(prior))
            files.extend([prior / "experiment.json", prior / "physics.json"])
            record["purpose"]["planned_changes"][-1] = (
                "Paired with 2112 at each gain. Only the arms in prep ticks 0 to 64 go via abduction then elbow flexion; frame 65 rejoins reference. Executed mode0 latents regenerated throughout. Same hand commands and G prescription. Compare within each gain."
            )
            require(
                read(prior / "experiment.json")["physics"]["acceptance_thresholds"]
                == record["physics"]["acceptance_thresholds"],
                "stereo gates drift",
            )
            for r in stereo:
                a = prior / "cases" / r["name"].replace("-clear", "")
                b = folder / "cases" / r["name"]
                files.extend(
                    a / k for k in ["scene.xml", "reference.npz", "input.npz", "profile.json"]
                )
                require(
                    all(sha(a / k) == sha(b / k) for k in ["scene.xml", "reference.npz"]),
                    "HIW assets drift",
                )
                z, y = np.load(a / "input.npz"), np.load(b / "input.npz")
                require(
                    all(np.array_equal(z[k], y[k]) for k in ["initial", "hands"])
                    and np.array_equal(z["body"][65:], y["body"][65:])
                    and np.array_equal(z["body"][:, :22], y["body"][:, :22])
                    and not np.array_equal(z["body"], y["body"]),
                    "prefix scope",
                )
        first = folder / "cases" / stereo[0]["name"]
        base_input = np.load(first / "input.npz")
        for r in stereo:
            path = folder / "cases" / r["name"]
            curr = np.load(path / "input.npz")
            require(
                all(sha(first / f) == sha(path / f) for f in ["scene.xml", "reference.npz"])
                and (
                    route_batch
                    or step_batch
                    or swing_batch
                    or (
                        all("bin_align" in v for v in stereo)
                        and all(
                            np.array_equal(curr[k], base_input[k]) for k in ("initial", "hands")
                        )
                        and np.array_equal(curr["body"][:, :22], base_input["body"][:, :22])
                        and np.array_equal(curr["body"][:, 29:], base_input["body"][:, 29:])
                        and np.array_equal(curr["body"][:491], base_input["body"][:491])
                        and np.array_equal(curr["body"][776:], base_input["body"][776:])
                    )
                    or (
                        r.get("idle_scope") == "arm"
                        and np.array_equal(curr["initial"], base_input["initial"])
                        and np.array_equal(curr["body"][:, :-7], base_input["body"][:, :-7])
                    )
                    or (
                        "pitch_relief" in r
                        and np.array_equal(curr["initial"], base_input["initial"])
                        and np.array_equal(curr["body"][:, :-2], base_input["body"][:, :-2])
                        and np.array_equal(curr["body"][:, -1], base_input["body"][:, -1])
                    )
                    or all(np.array_equal(curr[k], base_input[k]) for k in ["body", "initial"])
                )
                and (
                    ("release_delay" in r and all("release_delay" in v for v in stereo))
                    or np.allclose(
                        curr["hands"] / r["closure_gain"],
                        base_input["hands"] / stereo[0]["closure_gain"],
                        atol=1e-12,
                        rtol=0,
                    )
                ),
                "paired HIW",
            )
    if any("treatment" in r for r in record["cases"]):
        from bag import freeze as freeze_bag

        freeze_bag(folder, record, files, rt)
    if "sample:trash_wbc" in ids:
        prior = DAY / "20261213_2004_humano_replay"
        a = prior / "cases/sample_trash"
        b = folder / "cases/sample_trash_wbc"
        record["purpose"]["baseline_paths"].append(str(prior))
        record["purpose"]["planned_changes"].append(
            "Trash proxy: use source action.wbc finger targets by joint name clipped to target joint bounds instead of teleop fingers. Keep teleop event times for layout and projection. Same body reference, proxy geometry, bin and motion gates. No proxy admission to training."
        )
        files.extend(
            [prior / "experiment.json", prior / "physics.json"]
            + [a / k for k in ["scene.xml", "input.npz", "reference.npz", "profile.json"]]
        )

        def gates(cfg):
            return {
                k: v
                for k, v in cfg["physics"]["acceptance_thresholds"].items()
                if k not in ("marker", "bottle")
            }

        require(gates(read(prior / "experiment.json")) == gates(record), "trash gates")
        require(
            all(sha(a / f) == sha(b / f) for f in ["scene.xml", "reference.npz"]), "trash scene"
        )
        aa, bb = np.load(a / "input.npz"), np.load(b / "input.npz")
        require(
            all(np.array_equal(aa[k], bb[k]) for k in ["initial", "body"])
            and read(b / "profile.json")["frames_changed"] == 88,
            "paired trash commands",
        )
    pickups = [r for r in record["cases"] if r["task"] == "bottle" and not r.get("bulk")]
    if any(r.get("tension_parent") for r in pickups):
        from grail_tension import freeze as check_tension

        check_tension(folder, record, files)
    elif any(r.get("surface_parent") for r in pickups):
        from grail_contact import freeze as check_surface

        check_surface(folder, record, files)
    elif any(r.get("pose_gain") for r in pickups):
        from grail_pose import freeze as check_bottle_pose

        check_bottle_pose(folder, record, files)
    elif any(r.get("rescue") for r in pickups):
        from grail_rescue import freeze as check_recovery

        check_recovery(folder, record, files)
    elif any(r.get("grail_ranked") for r in pickups):
        from grail_ranked import freeze as check_grail_ranked

        check_grail_ranked(folder, record, files)
    elif any(r.get("roll_prep") for r in pickups):
        from tools.grail_shoulder import check as check_shoulder

        check_shoulder(folder, record, files)
    elif any(r.get("grail_batch") for r in pickups):
        from grail_batch import check as check_batch

        check_batch(folder, record, files)
    elif any(r.get("grail_parent") for r in pickups):
        from grail_retry import verify as verify_pickup

        verify_pickup(folder, record, files)
    elif pickups:
        paired = [r for r in pickups if r["start_y"] and r["closure_gain"] != 0.75]
        require(not paired or len(paired) == len(pickups), "separate batches required")
        prior = DAY / ("20261213_2046_humano_replay" if paired else "20261213_2037_humano_replay")
        files.extend([prior / "experiment.json", prior / "physics.json"])
        record["purpose"]["baseline_paths"].append(str(prior))
        record["purpose"]["planned_changes"].append(
            "Against 2046 matched start and commands, vary right closure amplitude only. G proposals use each actual hand path."
            if paired
            else "Against 2037 gain75 each variant changes only right closure amplitude OR only robot start and corresponding root reference Y, as specified by start_y in meters. No change to physical or motion gates. Record peak impact pairs. G proposals depend on measured hands. Unseen source and layout for new episodes, no causal comparison across demos."
        )
        require(
            read(prior / "experiment.json")["physics"]["acceptance_thresholds"]
            == record["physics"]["acceptance_thresholds"],
            "acceptance drift",
        )
        for r in pickups:
            require(r["ramp_ticks"] == 12, "closure window")
            first = prior / "cases" / ("grail_" + r["source_key"])
            if paired:
                first = first.with_name(first.name + f"-y{round(r['start_y'] * 100):02}")
                require(first.exists(), "no paired start")
            if not first.exists():
                require(r["closure_gain"] == 0.75 and not r["start_y"], "new source default")
                continue
            here = folder / "cases" / r["name"]
            files.extend(
                [first / f for f in ["input.npz", "profile.json", "scene.xml", "reference.npz"]]
            )
            require(
                all(sha(first / f) == sha(here / f) for f in ["scene.xml", "reference.npz"]),
                "paired scene",
            )
            a, b = np.load(first / "input.npz"), np.load(here / "input.npz")
            initial, body = a["initial"], a["body"]
            if not paired:
                initial[1] += r["start_y"]
                body[:, 1] += r["start_y"]
            require(
                np.array_equal(initial, b["initial"])
                and np.array_equal(body, b["body"])
                and (bool(paired) or not r["start_y"] or np.array_equal(a["hands"], b["hands"]))
                and np.array_equal(a["hands"][:, :7], b["hands"][:, :7])
                and np.allclose(
                    a["hands"][:, 7:] / 0.75 * r["closure_gain"],
                    b["hands"][:, 7:],
                    rtol=0,
                    atol=1e-12,
                ),
                "paired amplitude",
            )
    if any(r["task"] == "redcan" for r in record["cases"]):
        from openhlm import freeze as freeze_openhlm

        freeze_openhlm(folder, record, files)
        if any("deposit_mm" in r for r in record["cases"]):
            from deposit import freeze as check_deposit

            check_deposit(folder, record, files)
        elif any("edge_cm" in r for r in record["cases"]):
            from openhlm_return import freeze as check_return

            check_return(folder, record, files)
        elif any("withdraw_mm" in r for r in record["cases"]):
            from openhlm_retreat import freeze as check_retreat

            check_retreat(folder, record, files)
        elif any("pad_gain" in r for r in record["cases"]):
            from openhlm_pad import freeze as check_pad

            check_pad(folder, record, files)
        elif any(r.get("mobile") for r in record["cases"]):
            from openhlm_route import freeze as check_route

            check_route(folder, record, files)
        elif any(r.get("turn_step") for r in record["cases"]):
            from openhlm_turn import freeze as check_turn

            check_turn(folder, record, files)
        elif any(r.get("wrist_transfer") for r in record["cases"]):
            from openhlm_wrist import freeze as check_wrist

            check_wrist(folder, record, files)
        elif any(r.get("registered") for r in record["cases"]):
            from openhlm import match as match_openhlm

            match_openhlm(folder, record, files)
        else:
            from openhlm import recover

            recover(folder, record, files)
    elif any(r["task"] == "warehouse" for r in record["cases"]):
        from warehouse import freeze as freeze_factory

        freeze_factory(folder, record, files)
        if any("factory_sites" in r for r in record["cases"]):
            from warehouse_reset import freeze as freeze_resets

            freeze_resets(folder, record, files)
        if any("factory_phase" in r for r in record["cases"]):
            from warehouse_phase import freeze as check_factory_phase

            check_factory_phase(folder, record, files)
        elif any("extra_hold" in r for r in record["cases"]):
            from warehouse_hold import freeze as check_hold

            check_hold(folder, record, files)
    elif any("lift_wrist_cm" in r for r in record["cases"]):
        from cycle_wrist import match as match_wrist

        match_wrist(folder, record, files)
    elif any("hinge_profile" in r for r in record["cases"]):
        from cycle_fixture import match as match_fixture

        match_fixture(folder, record, files)
    elif any("stance_pct" in r for r in record["cases"]):
        from cycle_balance import match as match_balance

        match_balance(folder, record, files)
    elif any("avoid_cm" in r and r.get("cycle_fine") for r in record["cases"]):
        from cycle_approach import match as match_approach

        match_approach(folder, record, files)
    elif any(r.get("cycle_fine") for r in record["cases"]):
        from lid_cycle import match as match_cycle

        match_cycle(folder, record, files)
    if any(r.get("simple_transfer") for r in record["cases"]):
        from simple_batch import freeze as check_simple_batch

        check_simple_batch(folder, record, files)
    elif any(r["task"] == "faucet" for r in record["cases"]):
        from simple_turn import check as check_turn

        check_turn(folder, record, files)
    from dojo_batch import bind

    bind(folder, record, files)
    if any("guided_door" in r for r in record["cases"]):
        from tools.door_general import freeze as check_guided

        check_guided(folder, record, files)
    elif any("door_finger_weight" in r for r in record["cases"]):
        from tools.door_fingers import freeze as match_fingers

        match_fingers(folder, record, files)
        if any("door_local" in r for r in record["cases"]):
            from door_local import freeze as check_local

            check_local(folder, record, files)
    from autoqueue import binding as bind_queue

    if clock().get("bulk"):
        from tools.bulk_sources import bind
        bind(folder, record, files)
    bind_queue(record, files)
    if clock().get("campaign"):
        from efficiency import freeze as freeze_search
        freeze_search(record, files)
    save(
        folder / "comparison_diff.json",
        dict(
            **record["purpose"],
            matched_hashes=rt["model_sha256"],
            matches=dict(robot=True, pd=True, quality_limits=True, runtime=True),
            changes_by_case={r["name"]: r["reference"] for r in record["cases"]},
        ),
    )
    record["preflight"].update(
        comparison_diff_path="comparison_diff.json",
        passed=True,
        evidence_paths=["runtime.json", "physics.json", "hashes.json"],
    )
    record["execution"].update(
        started_at="started.txt",
        ended_at="timing.json",
        contract_sha256="contract.sha256",
        audit_path="execution_audit.json",
        timing_path="timing.json",
        results_path="cases/*/try*/result.json",
    )
    files.extend(folder / k for k in ["physics.json", "comparison_diff.json", "runtime.json"])
    save(folder / "hashes.json", {str(k): sha(k) for k in sorted(set(files))})
    if any(r.get("task") == "carton" for r in record["cases"]):
        from carton_transfer import PUBLICATION

        record["metrics"]["carton_publication"] = PUBLICATION
    from autoqueue import atomic

    atomic(folder / "experiment.json", record)
    save(
        folder / "contract.sha256", {k: sha(folder / k) for k in ["experiment.json", "hashes.json"]}
    )
    verify_contract(folder)


def proposals(m, row, x):
    if row.get("lane") == "mp_can":
        from mp_can import sites

        return sites(m, row, x)
    if row.get("door_local"):
        return row["door_local"]["sites"]
    if row.get("transfer_sites"):
        return row["transfer_sites"]
    if row.get("factory_phase"):
        return row["factory_phase"]["sites"]
    if row.get("factory_sites"):
        return row["factory_sites"]
    if row.get("cycle_fine"):
        from lid_cycle import sites

        return sites()
    if row["task"] == "cycle":
        return [[0, 0.035], [0, -0.035], [-0.05, 0], [0.05, 0]]
    p = landmarks(m, np.c_[x[:, :7], x[:, indices(m, BODY)]], x[:, indices(m, HAND)])
    if row["task"] == "faucet":
        from simple_turn import project

        delta = project(row, p)
    elif row["task"] == "warehouse":
        from warehouse import delta as shift

        delta = shift(row, p)
    elif row["task"] == "soap":
        from soap import project

        delta = project(row, p)
    elif row["task"] == "basket":
        from retail import project

        delta = project(row, p)
    elif row["task"] == "washer":
        pts = p[65:-35, 1, 1:3, :].mean(1)
        # Dropping over the top of the round door; choose the first low stretch before withdrawal.
        t0 = int(np.argmax(pts[:, 2]))
        end = np.where((pts[t0:, 2] < 0.71) & (pts[t0:, 1] > 3.75))[0]
        if len(end):
            pts = pts[t0 + end[0] : t0 + end[0] + 45]
        low = pts[pts[:, 2] < 0.72]
        if len(low) == 0:
            low = pts
        point = low[low[:, 1] >= np.percentile(low[:, 1], 90)].mean(0)
        delta = np.array([3.035, 4.084]) - point[:2]
    elif row["task"] == "carton":
        pts = p[65:-35, :, 1:3, :].mean(2)
        both = pts.mean(1)
        ix = np.argmin(
            abs(both[:, 2] - 0.90)
            + abs(np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1) - 0.44)
            + 0.4 * abs(both[:, 0] - 6.12)
        )
        delta = np.array([6.12, 4.35]) - both[ix, :2]
    elif row["task"] == "bottle":
        # Align measured finger/palm landmarks to recorded object-relative landmarks.
        from external import grail

        ref, _, hand = grail(row["grail_data"])
        refpts = landmarks(m, ref, hand)
        sl = slice(row["closure"] - 4, row["closure"] + 10)
        shift = p[65 : 65 + len(ref)][sl, row["side"]] - refpts[sl, row["side"]]
        delta = np.median(shift[:, :, :2], axis=(0, 1))
    elif row["task"] in ("bin", "marker", "redcan"):
        t = 65 + row["closure"]
        vals = p[t - 4 : t + 10, row["side"]]
        estimate = 0.5 * (vals[:, 3] + vals[:, 1:3].mean(1))
        delta = np.median(estimate[:, :2], axis=0) - row["object_start"][:2]
    else:
        raise ValueError(row["task"])
    return [
        (delta + 0.01 * np.array(v)).tolist()
        for v in [
            (0, 0),
            (0, -1),
            (0, 1),
            (1, 0),
            (-1, 0),
            (1, -1),
            (-1, -1),
            (1, 1),
            (-1, 1),
            (0, -2),
            (0, 2),
            (2, 0),
            (-2, 0),
        ]
    ]


def run(case, q, tape, commands=None):
    row = read(case / "profile.json")
    z = commands if commands is not None else np.load(case / "input.npz")
    m = model(case)
    a, r, s = simulate(m, row, q, z["hands"], z["body"], tape)
    a.update(copied=0, mixed=0, coverage=a["frames"] / len(z["hands"]))
    if row.get("lane") == "trash" or (row.get("cycle_fine") and row["lane"] == "sonic"):
        raw = np.stack(
            pq.read_table(row["raw"], columns=["action.motion_token"])[
                "action.motion_token"
            ].to_numpy()
        )
        generated = r["token_state"][65 : 65 + len(raw)].astype(np.float32)
        a["same_float32_bytes"] = sum(p.tobytes() == q.tobytes() for p, q in zip(raw, generated))
    if row["source"] == "HumanoidDojo":
        raw = np.stack(pq.read_table(row["raw"], columns=["action"])["action"].to_numpy())[:, :64]
        generated = r["token_state"][65 : 65 + len(raw)].astype(np.float32)
        a["same_float32_bytes"] = sum(p.tobytes() == q.tobytes() for p, q in zip(raw, generated))
    if a["status"] == "complete":
        ref = np.load(case / "reference.npz")
        if row.get("lane") == "hiw_stereo":
            from step_path import diagnostics

            a["gait"] = diagnostics(m, r["qpos"], z["body"])
            from step_path import bin_geometry

            a["bin_audit"] = bin_geometry(m, r["qpos"], row)
        if row.get("lane") in ("hiw_stereo", "trash"):
            diff = r["qpos"][65 : 65 + len(ref["pose"]), indices(m, BODY)] - ref["pose"][:, 7:]
            if "bend_crad" in row:
                from hiw_clearance import phases

                a["phase_tracking"] = phases(diff, row)
            if row.get("lane") == "trash" and "events" in row:
                e = row["events"]
                error = np.mean(diff**2, axis=1) ** 0.5
                sections = [
                    65,
                    e["opening"] + 60,
                    e["anchor"] - 111,
                    e["close"] + 50,
                    e["start"],
                    e["stop"],
                    e["release"],
                    65 + len(diff),
                ]
                a["phase_tracking"] = []
                for left, right in zip(sections, sections[1:]):
                    if right <= left:
                        continue
                    mask = slice(left - 65, right - 65)
                    sq = diff[mask] ** 2
                    avg = sq.mean(0)
                    bad = error[mask] > 0.19
                    a["phase_tracking"].append(
                        dict(
                            start=left,
                            stop=right,
                            p95=np.percentile(error[mask], 95),
                            ticks_over=int(bad.sum()),
                            main=[
                                dict(name=BODY[j], rms=avg[j] ** 0.5, bias=diff[mask, j].mean())
                                for j in np.argsort(-avg)[:5]
                            ],
                        )
                    )
            a["by_joint"] = {
                name: dict(
                    bias_rad=v.mean(),
                    rms_rad=np.mean(v * v) ** 0.5,
                    p95_rad=np.percentile(abs(v), 95),
                )
                for name, v in zip(BODY, diff.T)
            }
        if "target" in row and row["task"] != "bottle":
            pts = landmarks(
                m,
                np.c_[r["qpos"][:, :7], r["qpos"][:, indices(m, BODY)]],
                r["qpos"][:, indices(m, HAND)],
            )
            a["sampled_hand_centers_5hz_m"] = pts[65 : -row["tail"] : 10, :, 1:3, :].mean(2)
        if row.get("treatment", {}).get("factor") == "arm_refine":
            from bag_refine import fidelity as bag_fidelity

            a["bag_fidelity"] = bag_fidelity(m, ref, r["qpos"])
        if "door_finger_weight" in row:
            from tools.washer_refine import metrics as door_metrics

            a["door_fidelity"] = door_metrics(m, ref, r["qpos"])
        if "washer_blend" in row:
            from tools.washer_refine import metrics as washer_metrics

            a["washer_fidelity"] = washer_metrics(m, ref, r["qpos"])
        if row.get("lane") == "mp_can":
            from mp_can import fidelity

            a["can_fidelity"] = fidelity(m, ref, r["qpos"])
        if row["task"] == "basket":
            from retail import precision

            from tools.review_basket import posture

            a["basket_review"] = posture(m, r["qpos"])
            a["basket_fidelity"] = precision(m, ref, r["qpos"])
            a["flags"].extend(a["basket_fidelity"]["flags"])
        if "pad_gain" in row or "pitch_relief" in row:
            from openhlm_pad import fidelity

            a["pad_fidelity"] = fidelity(m, ref, r["qpos"])
        if "balance_mode" in row:
            from tools.precision import features, aggregate, flags as strict_flags

            scores = aggregate(
                features(m, ref["pose"], ref["measured"], r["qpos"][65 : 65 + len(ref["pose"])])
            )
            a["faucet_fidelity"] = dict(metrics=scores, flags=strict_flags(scores))
        a["deformation"], flags = shape(m, ref["pose"], ref["measured"], r["qpos"])
        a["flags"] += flags
        a["quality"] = not a["flags"]
        a["accepted"] = a["quality"] and a["physical"]
        if commands is not None:
            from efficiency import clock

            admission.apply(a, admission.policy(clock()))
        if "resume_marker" in row and a["accepted"]:
            from tools.review_marker import review as check_marker

            a["marker_geometry"] = check_marker(m, r["qpos"], a)
        if ("deposit_mm" in row or "pitch_relief" in row) and a["physical"]:
            from deposit import check_motion

            a["support_audit"] = check_motion(m, row, r["qpos"])
        if row["task"] == "warehouse":
            from tools.review_warehouse import phase

            a["handle_phase"] = phase(m, r["qpos"], z["hands"], ref["measured"])
        if row["task"] == "carton":
            from carton_review import audit as carton_audit

            a["carton_review"] = carton_audit(m, r["qpos"])
            if a["accepted"]:
                from carton_review import terminal

                a["carton_support"] = terminal(m, r["qpos"], a)
        if row["task"] == "soap" and (a["physical"] or a["soap"]["warnings"] == ["released"]):
            from tools.contact_quality import measure, issues

            contact = measure(m, row, r["qpos"])
            a["soap_contact"] = dict(contact=contact, flags=issues("soap", contact))
            if row.get("soap_edit", {}).get("kind") == "brake":
                from surface_drift import contact_windows

                a["soap_contact"]["spans"] = contact_windows(m, r["qpos"], row, contact)
        if row.get("release_review_required"):
            from delivery.placement_review import released_on_cue

            a["publication_release"] = released_on_cue(row, a)
    return a, r, s


def publishable(a):
    if admission.policy(a) == admission.PHYSICAL:
        return a["accepted"] and admission.physical_pass(a)
    return bool(
        a["accepted"]
        and a.get("publication_release", True)
        and (
            a.get("soap_contact", {}).get("flags") == [] if "soap" in a else "soap_contact" not in a
        )
        and not a.get("support_audit", {}).get("flags")
        and not a.get("pad_fidelity", {}).get("violations")
        and not a.get("door_fidelity", {}).get("flags")
        and not a.get("washer_fidelity", {}).get("flags")
        and not a.get("can_fidelity", {}).get("flags")
        and not a.get("marker_geometry", {}).get("warnings")
        and not a.get("cycle_review", {}).get("warnings")
        and not a.get("handle_phase", {}).get("warnings")
        and not a.get("carton_review", {}).get("warnings")
        and not a.get("carton_support", {}).get("warnings")
        and ("basket" not in a or a.get("basket_review", {}).get("warnings") == [])
    )


def replay(path):
    z = np.load(path / "commands.npz")
    from efficiency import clock, quality
    campaign = clock().get("campaign")
    a, r, s = run(path.parent, z["initial"], z["tokens"], z if campaign else None)
    if campaign:
        spec = read(path / "plan.json")
        require(digest(z["body"]) == spec["body_sha"] and digest(z["hands"]) == spec["hand_sha"], "variant drift")
        a["strict_precheck"] = quality(model(path.parent),read(path.parent / "profile.json"),
             np.load(path.parent / "reference.npz"),a,r["qpos"])
    old = read(path / "result.json")
    a["matched"] = {k: old[k] == a[k] for k in MATCH + ["deformation", "flags"]}
    a["exact"] = all(a["matched"].values())
    if "soap_contact" in old:
        a["matched"]["soap_contact"] = a.get("soap_contact") == old["soap_contact"]
    if "soap" in old:
        a["matched"]["soap"] = a["soap"] == old["soap"]
        a["exact"] = all(a["matched"].values())
    if "basket" in old:
        for k in ("basket", "basket_fidelity", "basket_review"):
            a["matched"][k] = a[k] == old[k]
        a["exact"] = all(a["matched"].values())
    if "door_fidelity" in old:
        a["matched"]["door_fidelity"] = a["door_fidelity"] == old["door_fidelity"]
    if "washer_fidelity" in old:
        a["matched"]["washer_fidelity"] = a["washer_fidelity"] == old["washer_fidelity"]
    if "marker_geometry" in old:
        a["matched"]["marker_geometry"] = a.get("marker_geometry") == old["marker_geometry"]
    if "faucet_fidelity" in old:
        a["matched"]["faucet_fidelity"] = a["faucet_fidelity"] == old["faucet_fidelity"]
        a["exact"] = all(a["matched"].values())
    if "can_audit" in old:
        for k in ("can_audit", "can_fidelity"):
            a["matched"][k] = a[k] == old[k]
        a["exact"] = all(a["matched"].values())
    if "publication_release" in old:
        a["matched"]["publication_release"] = (
            a.get("publication_release") == old["publication_release"]
        )
        a["exact"] = all(a["matched"].values())
    if "original_horizon" in old:
        a["matched"]["original_horizon"] = a["original_horizon"] == old["original_horizon"]
        a["exact"] = all(a["matched"].values())
    if "handle_phase" in old:
        a["matched"]["handle_phase"] = a["handle_phase"] == old["handle_phase"]
        a["exact"] = all(a["matched"].values())
    if "support_audit" in old:
        a["matched"]["support_audit"] = a.get("support_audit") == old["support_audit"]
    if "pad_fidelity" in old:
        a["matched"]["pad_fidelity"] = a.get("pad_fidelity") == old["pad_fidelity"]
    if "redcan" in old:
        a["matched"]["redcan"] = a.get("redcan") == old["redcan"]
        a["exact"] = all(a["matched"].values())
    if "lever" in old:
        a["matched"]["lever"] = a.get("lever") == old["lever"]
    if "warehouse" in old:
        a["matched"]["warehouse"] = a.get("warehouse") == old["warehouse"]
        a["exact"] = all(a["matched"].values())
    if "cycle_review" in old:
        a["matched"]["cycle_review"] = a.get("cycle_review") == old["cycle_review"]
        a["exact"] = all(a["matched"].values())
    if "carton_support" in old:
        a["matched"]["carton_support"] = a.get("carton_support") == old["carton_support"]
    if "carton_review" in old:
        a["matched"]["carton_review"] = a.get("carton_review") == old["carton_review"]
        a["exact"] = all(a["matched"].values())
    a["exact"] = all(a["matched"].values())
    if campaign:
        a["matched"]["strict_precheck"] = (
            a["strict_precheck"] == old["strict_precheck"] and admission.precheck_pass(a)
        )
        a["matched"]["admission"] = (
            admission.policy(a) == admission.policy(old) == admission.frozen_policy(path.parents[2])
        )
        a["exact"] = all(a["matched"].values())
    a["certified"] = publishable(a) and a["exact"]
    save(path / "replay.json", a)
    require(a["certified"], "independent replay mismatch")


def job(case):
    from efficiency import clock, search
    if clock().get("campaign"):
        return search(case)
    start = time.monotonic()
    row = read(case / "profile.json")
    z = np.load(case / "input.npz")
    m = model(case)
    tape = None
    offsets = [[0.0, 0.0]]
    selected = None
    tried = 0
    reason = "exhausted"
    for k, offset in enumerate(offsets):
        path = case / f"try{k:02}"
        path.mkdir()
        q = z["initial"]
        if row.get("lane") == "mp_can":
            q[50:52] += offset
        elif row["task"] in ("bottle", "bin", "marker", "redcan"):
            idx = m.joint("O11_free" if row["task"] == "marker" else "payload_free").qposadr[0]
            q[idx : idx + 2] += offset
        else:
            q[:2] += offset
        save(
            path / "plan.json",
            dict(
                initial=q,
                offset=offset,
                parent="try00"
                if k
                else (
                    "mode0 then mode0 with planner"
                    if row.get("mobile", {}).get("full")
                    else "mode0 then mode1"
                    if "mobile" in row
                    else "mode0"
                ),
            ),
        )
        d = mj.MjData(m)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        if robot_overlap(m, d):
            save(path / "invalid.json", dict(reason="overlap"))
            continue
        a, r, s = run(case, q, tape)
        if k == 1 and row.get("preview_delay"):
            from grail_pose import check_prefix

            check_prefix(case, row, r)
        tried += 1
        save(path / "result.json", a)
        print(case.name, k, a["status"], a["physical"], a.get("flags"), a.get("end"), flush=True)
        if a["status"] != "complete":
            if not k:
                reason = "incomplete tape"
                break
            continue
        if not k:
            tape = r["token_state"]
        require(
            digest(tape) == a["token_sha"] and row["hand_sha"] == a["hand_sha"], "command drift"
        )
        if row["task"] == "faucet" and not k:
            from simple_turn import BASE as simple_base, diagnostics

            report = dict(fingers=diagnostics(m, row, r["qpos"]))
            if "sweep_cm" not in row:
                direct = read(simple_base / "cases" / str(row["episode"]) / "try00/result.json")
                keys = (
                    "token_sha",
                    "hand_sha",
                    "integration_sha",
                    "trace_sha",
                    "motor_sha",
                    "velocity_sha",
                    "steps",
                )
                require(all(direct[j] == a[j] for j in keys), "1652 direct replay mismatch")
                report["parent_match"] = True
            save(case / "lever.json", report)
        if row.get("factory_phase"):
            if not k:
                from warehouse_phase import verify as verify_phase

                verify_phase(a, row)
        elif row.get("extra_hold"):
            from warehouse_hold import verify as verify_hold

            expected_sites = verify_hold(k, row, a)
        if row.get("lane") == "openhlm" and not row.get("registered"):
            from openhlm import verify_resume

            verify_resume(row, a, k)
        if not k and row.get("door_local"):
            from door_local import verify as check_local

            check_local(row, a)
        if not k and row.get("factory_sites"):
            from warehouse_reset import verify as verify_factory

            verify_factory(row["episode"], a)
        if not k and row.get("cycle_fine") and "avoid_cm" not in row:
            from lid_cycle import verify_direct

            verify_direct(row, a)
        if publishable(a):
            np.savez_compressed(path / "commands.npz", initial=q, hands=z["hands"], tokens=tape)
            np.savez_compressed(path / "start.npz", **s)
            np.savez_compressed(path / "frames.npz", **r)
            subprocess.run([sys.executable, "-B", __file__, "replay", str(path)], check=True)
            selected = path.name
            reason = "certified"
            break
        if not k:
            choices = proposals(m, row, r["qpos"])
            if row.get("extra_hold") and not row.get("factory_phase"):
                require(choices == expected_sites, "XY schedule changed")
            if row.get("tension_parent"):
                from grail_tension import project as project_tension

                choices = project_tension(case, m, row, r["qpos"], a, choices)
            elif row.get("surface_parent"):
                from grail_contact import project as project_bottle

                choices = project_bottle(case, m, row, r["qpos"], a)
            elif row.get("grip_search"):
                from grail_retry import sites as grip_sites

                choices = grip_sites(row, a, choices)
            elif row.get("placement_branch"):
                from placement_refine import sites

                choices = sites(row["placement_branch"], choices[0], a)
            elif row.get("tilt_search"):
                from carton_support import next_sites

                choices = next_sites(row, a, choices[0])
            elif row.get("support_search"):
                from carton_support import additional

                choices = additional(row, a, choices[0])
            elif row.get("carton_transfer"):
                from carton_transfer import transferred_sites

                choices = transferred_sites(choices[0])
                if row.get("resume_carton"):
                    from carton_transfer import remaining

                    choices = remaining(a, choices)
            elif row.get("carton_spacing"):
                from carton_transfer import offsets as sweep

                choices = sweep(choices[0])
            elif row.get("resume_marker"):
                from tools.marker_resume import project as remaining_marker

                choices = remaining_marker(case, m, row, r["qpos"], a)
            elif row.get("contact_parent"):
                from marker_contact import project as align_contacts

                choices = align_contacts(case, m, row, r["qpos"], a)
            elif row.get("marker_transfer"):
                from marker_transfer import offsets as transferred_sites

                choices = transferred_sites(choices[0])
            elif row.get("axial"):
                from tools.lift_ik import extend

                choices = extend(case, np.asarray(choices[0]), a)
            if "matched_position" in row:
                match = row["matched_position"]
                choices = [match] + [v for v in choices if not np.array_equal(v, match)]
            offsets.extend(choices)
            save(
                case / "placement.json",
                dict(
                    offsets=offsets,
                    method="authored reset neighborhood after invalid G offsets"
                    if row.get("placement_branch") == "R02-9-near"
                    else "matched parent placement first, then measured G center and neighbors"
                    if "matched_position" in row
                    else "fixed tape at frozen door_local.sites"
                    if row.get("door_local")
                    else "fixed tape at frozen factory_sites"
                    if row.get("factory_sites") or row.get("transfer_sites")
                    else "fixed tape, observed hand projection and neighbors"
                    if row["task"] != "cycle"
                    else "prelisted XY",
                    parent=a["trace_sha"],
                ),
            )
    save(
        case / "done.json",
        dict(
            selected=selected,
            attempts=tried,
            reason=reason,
            wall_s=time.monotonic() - start,
            end=now(),
        ),
    )


def mode_summary(rows):
    windows = {}
    for r in rows:
        cfg = r.get("mobile")
        if not cfg:
            spec = "全程 mode0"
        else:
            last = f"第 {cfg['stop'] - 1} 帧" if "stop" in cfg else "末帧"
            encoder = "mode0" if cfg.get("full") else "mode1"
            spec = f"第 {cfg['start']} 帧至{last} 使用 {encoder} 与 V2 速度规划，其他帧使用 mode0"
        windows.setdefault(spec, []).append(r["name"])
    if len(windows) == 1:
        return next(iter(windows))
    return "，".join("、".join(names) + " " + spec for spec, names in windows.items())


def launch(ids):
    folder = new_folder()
    print(folder, flush=True)
    start = now()
    t = time.monotonic()
    (folder / "started.txt").write_text(start)
    try:
        freeze(folder, ids)
        t1 = time.monotonic()

        def worker(row):
            case = folder / "cases" / row["name"]
            with (case / "run.log").open("x") as f:
                return subprocess.run(
                    [sys.executable, "-B", __file__, "job", str(case)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                ).returncode

        rows = read(folder / "experiment.json")["cases"]
        with ThreadPoolExecutor(2) as pool:
            status = list(pool.map(worker, rows))
        verify_contract(folder)
        save(
            folder / "simulation.json", dict(end=now(), wall_s=time.monotonic() - t1, status=status)
        )
        require(not any(status), "worker error")
        audit = {}
        for row in rows:
            c = folder / "cases" / row["name"]
            result = read(c / "done.json")
            attempts = sorted(c.glob("try*/result.json"))
            require(len(attempts) == result["attempts"], "count")
            for p in attempts:
                a = read(p)
                direct = "mode0 measured quaternion"
                if "mobile" in row and p.parent.name == "try00":
                    from mobile import mode_label, PLAN, scheduled

                    cfg = row["mobile"]
                    ticks = list(scheduled(cfg, a["frames"]))
                    require(
                        a["mode1_ticks"]
                        == (0 if cfg.get("full") else max(0, a["frames"] - cfg["start"]))
                        and a["mode0_ticks"] + a["mode1_ticks"] == a["frames"]
                        and [u["tick"] for u in a["planner_calls"]] == ticks
                        and all(
                            u["seed"] == cfg["seed_start"] + j
                            for j, u in enumerate(a["planner_calls"])
                        )
                        and PLAN in a["loaded"]
                        and a["local_sha"] == row["local_sha"],
                        "mode1 audit",
                    )
                    if ticks:
                        direct = mode_label(cfg, a["frames"])
                plan = read(p.parent / "plan.json")
                generated = plan.get("generated",p.parent.name == "try00")
                if "recipe" in plan and a["status"] == "complete":
                    require(plan["hand_sha"] == a["hand_sha"] and a["copied"] == a["mixed"] == 0,"campaign input drift")
                    if not generated:
                        origin = read(c / plan["parent"] / "result.json")
                        require(all(a[k] == origin[k] for k in ("hand_sha","token_sha")),"G audit")
                require(
                    a["mode"] == (direct if generated else "exact decoder replay")
                    and all(
                        v
                        == [
                            read(folder / "runtime.json")["model_sha256"][k],
                            ["CPUExecutionProvider"],
                        ]
                        for k, v in a["loaded"].items()
                    ),
                    "interface",
                )
            if result["selected"]:
                require(read(c / result["selected"] / "replay.json")["certified"], "uncertified")
            if "matched_position" in row:
                paired = read(c / "try01/plan.json")
                prior = Path(row["pose_parent"])
                require(
                    paired["initial"] == read(prior / "plan.json")["initial"]
                    and paired["offset"] == row["matched_position"]
                    and read(c / "try01/result.json")["initial_sha"]
                    == read(prior / "replay.json")["initial_sha"],
                    "paired trial reset mismatch",
                )
            audit[c.name] = result
        end = now()
        total = time.monotonic() - t
        save(
            folder / "timing.json",
            dict(
                start=start,
                end=end,
                planning_freeze_s=t1 - t,
                simulation_and_review_s=total - (t1 - t),
                rendering_s=0,
                total_s=total,
            ),
        )
        save(folder / "execution_audit.json", dict(passed=True, cases=audit))
        mode = mode_summary(rows)
        (folder / "REPORT.md").write_text(
            f"# {folder.name}\n\n{start} 至 {end}。准备和冻结 {t1 - t:.2f} 秒，模拟和复验 {total - t1 + t:.2f} 秒，渲染 0 秒，总计 {total:.2f} 秒。\n\n实现基线 {BASE.name}。本批配对基线与改动见 comparison_diff.json。HUMANO G1 Dex3，SONIC 1.0 CPU，ORT 1.23.2，TRT 10.13.0.35。姿态重定向，经{mode}在线编码后固定命令试位，独立进程从初态复验。源码和判据版本见 experiment.json 和 hashes.json。运行审计通过。采用局部重建场景，结果仅限本次任务配置。\n\n"
            + f"独立认证 {sum(bool(x['selected']) for x in audit.values())}/{len(audit)} 个配置，涉及 {len({r['raw_sha'] for r in rows})} 条源示范。\n\n"
            + "\n".join(f"- {k} 共 {v['attempts']} 次，{v['reason']}" for k, v in audit.items())
        )
        print(audit, flush=True)
    except BaseException:
        save(folder / "technical_error.json", dict(time=now(), stack=traceback.format_exc()))
        raise


if __name__ == "__main__":
    if sys.argv[1] in ["job", "replay"]:
        p = Path(sys.argv[2])
        verify_contract(p.parents[1 if sys.argv[1] == "job" else 2])
        (job if sys.argv[1] == "job" else replay)(p)
    else:
        launch(sys.argv[1:])
