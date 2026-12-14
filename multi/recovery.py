"""Freeze all simulation inputs, models, code, rules and budgets before integration."""

import datetime
import platform
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from humano.mt.sonic.policy_parameters import kds, kps

from sonic_transfer.common import (
    BODY,
    CONFIG,
    NET,
    ROOT,
    TZ,
    R,
    now,
    read,
    require,
    save,
    sha,
)
from sonic_transfer.quality import LIMITS
from sonic_transfer.source import model


def new_folder():
    stamp = datetime.datetime.now(TZ)
    parent = ROOT / "experiments" / stamp.strftime("%Y-%m/%d")
    parent.mkdir(parents=True, exist_ok=True)
    name = stamp.strftime("%Y%m%d_%H%M_teleop_hand_xy")
    for seq in range(1, 1000):
        folder = parent / (name if seq == 1 else f"{name}_{seq:02d}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(name)


def verify_contract(folder):
    require(__debug__, "Optimized Python is not supported")
    for name, h in read(folder / "contract.sha256").items():
        require(sha(folder / name) == h, "Contract drift " + name)
    for name, h in read(folder / "hashes.json").items():
        require(sha(folder / name) == h, "Input drift " + name)


def interface(stage, mode, target, ik=False):
    return dict(
        stage=stage,
        mode=mode,
        lower_body_interface="SONIC 1.0 CPU decoder",
        upper_body_interface="same decoder + Dex3 PD",
        action_fields_units_frames="world reference xyz m wxyz + 29 rad -> 64D latent or fixed generated latent; 14 finger rad",
        target_source=target,
        interpolation="50Hz references, Slerp, hold latent and hand x4 at 200Hz",
        ik_used=ik,
        native_prefix_source_and_hash="none, 0 frames copied/blended",
        handoff_rule="fresh initial, zero velocity, prime controller for each attempt",
    )


import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from sources import teleop
from physics import simulate
from sources import DAY, HERE, E, S, T, X, mj

from sonic_transfer.common import digest
from sonic_transfer.records import CAP, CHECK, FIXTURE, PACKAGE, SKILLS, WRAPPER
from sonic_transfer.simulation import robot_overlap


# Each displacement is tested against the same commands generated at the source reset.
PARENT = DAY / "20261213_1651_multi_sonic_humano"


def cases():
    for ep in [539, 737, 738, 540, 241, 242, 639]:
        yield str(ep), teleop, (ep,)


def offsets(row):
    if row["task"] == "faucet":
        candidates = [
            (0.12, 0),
            (0.10, 0.02),
            (0.13, 0.02),
            (0.11, -0.02),
            (0.14, -0.02),
            (0.09, 0.04),
            (0.13, 0.04),
            (0.10, -0.04),
            (0.15, 0.0),
            (0.15, 0.04),
            (0.12, 0.06),
            (0.08, 0.02),
            (0.06, 0.02),
            (0.04, -0.04),
            (0.08, -0.06),
            (0.12, -0.06),
            (0.15, -0.06),
            (0.16, 0.02),
            (0.16, -0.03),
            (0.15, 0.07),
            (0.05, 0.05),
            (0.05, -0.08),
            (0.09, -0.08),
            (0.15, -0.08),
        ]
    elif row["task"] == "trash_can":
        candidates = [
            (x, y)
            for x in [0.06, 0.04, 0.08, 0.02, 0.1, 0.0]
            for y in [0.06, 0.03, 0.09, 0.0, 0.12]
            if (x, y) != (0.0, 0.0)
        ]
    elif row["task"] == "door":
        candidates = [
            (x, y) for x in [0.20, 0.26, 0.30, 0.34, 0.38] for y in [0, -0.1, 0.1, -0.20, 0.2]
        ]
    else:
        candidates = [
            (x, y) for x in [0.12, 0.18, 0.22, 0.26] for y in [0, 0.06, -0.06, 0.12, -0.12]
        ]
    return [[0.0, 0.0]] + [list(pt) for pt in candidates]


def freeze(folder):
    require(__debug__ and not (folder / "experiment.json").exists(), "Requires fresh experiment")
    created = now()
    record = read(CAP / "docs/experiment-record.template.json")
    subprocess.run(
        [str(WRAPPER), str(CHECK), "--load-models", "--out", str(folder / "runtime.json")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    rt = read(folder / "runtime.json")
    require(
        rt["passed"]
        and rt["sessions_loaded"]
        and len(rt["model_sha256"]) == 3
        and rt["sonic_version"] == "1.0"
        and rt["actual_session_providers"]
        == {k: ["CPUExecutionProvider"] for k in rt["model_sha256"]}
        and rt["versions"]["mujoco"] == "3.3.6"
        and rt["versions"]["tensorrt"] == "10.13.0.35"
        and rt["versions"]["onnxruntime"] == "1.23.2",
        "Unexpected runtime",
    )
    require(
        sha(R) == "8d120ef823a27c96eae88aec07796e224615afe0f289a5a3ab4eaf6c3cf72c91",
        "Wrong G1 model",
    )
    record.update(
        experiment_id=folder.name, created_at=created, record_status="frozen_before_physics"
    )
    record["runtime"].update(
        actual_loaded_session_evidence="runtime.json",
        model_hashes=rt["model_sha256"],
        python_version=platform.python_version(),
        gear_sonic_package_version=rt["versions"]["gear_sonic"],
        render_device="MuJoCo EGL GPU0 offline",
    )
    files = [
        R,
        CONFIG,
        WRAPPER,
        CHECK,
        CAP / "runtime/humano-cpu.json",
        *SKILLS,
        *[NET / k for k in rt["model_sha256"]],
    ]
    mt = ROOT / "HUMANO/src/humano/mt"
    for base, paths in [
        (PACKAGE.parent, [*PACKAGE.glob("*.py"), FIXTURE, PACKAGE.parent / "run.sh"]),
        (ROOT, list(mt.rglob("*.py"))),
    ]:
        for p in paths:
            dest = folder / "snapshot" / p.relative_to(base)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            files.extend([p, dest])
    physics = {}
    for p in [
        *HERE.glob("*.py"),
        HERE / "go",
        ROOT / "HUMANO/src/humano/datasets/sonic_replay_export.py",
    ]:
        dest = folder / "snapshot/multi" / p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, dest)
        files.extend([dest, p])
    files.extend(
        [
            T / "meta/info.json",
            T / "meta/modality.json",
            T / "data/chunk-000/episode_000000.parquet",
            X / "OpenHLM_reference.json",
            X / "data.json",
            Path.home() / ".codex/skills/sonic-headless-render/SKILL.md",
        ]
    )
    files.extend(
        S / "src/simple/tasks" / f"g1_wholebody_{t}_teleop.py"
        for t in ["open_trash_can", "open_faucet", "close_door", "open_oven", "push_office_chair"]
    )
    files.extend(
        E / "humanoid_benchmark/robocasa/environments/ithor_bathroom/tasks" / p
        for p in ["articulation.py", "composite/articulation_cycles.py"]
    )
    for ep, func, args in cases():
        t = time.monotonic()
        case = folder / "cases" / ep
        case.mkdir(parents=True)
        row, q, body, h = func(case, *args)
        original = PARENT / "cases" / ep
        reference = read(original / "profile.json")
        require(
            sha(case / "scene.xml") == sha(original / "scene.xml")
            and digest(q) == reference["initial_sha"]
            and digest(body) == reference["body_sha"]
            and digest(h) == reference["hand_sha"],
            "calibration input drift",
        )
        files.extend(original / k for k in ["profile.json", "scene.xml", "try00/result.json"])
        row["original_hand_sha"] = digest(h)
        row["right_finger_gain"] = 0.62
        h[:, 7:] *= 0.62
        m = model(case)
        d = mj.MjData(m)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        require(
            m.nu == 43 and m.opt.timestep == 0.005 and not robot_overlap(m, d), "bad reset " + ep
        )
        require(
            np.isfinite(body).all() and body.shape == (len(h) + 1, 36) and h.shape == (len(h), 14),
            "commands",
        )
        if row["source"] == "SIMPLE-Teleop":
            src = HERE / "inputs/teleop"
            files.extend([src / f"{ep}.json", src / "info.json", src / "sha.txt"])
        if "parent" in row:
            parent = Path(row["parent"])
            files.extend(parent / p for p in ["replay.json", "evidence.npz", "result.json"])
        files.append(Path(row["raw"]))
        row.update(
            name=ep,
            reset_xy_offsets=offsets(row),
            initial=q,
            initial_sha=digest(q),
            body_sha=digest(body),
            hand_sha=digest(h),
            ticks=len(h),
            planning_s=time.monotonic() - t,
            raw_sha=sha(row["raw"]),
        )
        record["cases"].append(row)
        np.savez_compressed(case / "input.npz", initial=q, hands=h, body=body)
        save(case / "profile.json", row)
        files.extend(case.iterdir())
        files.extend(Path(e.get("file")) for e in ET.parse(case / "scene.xml").iter("mesh"))
        physics[ep] = {
            k: getattr(m, k)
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
            gravity=m.opt.gravity,
            iterations=m.opt.iterations,
            integrator=int(m.opt.integrator),
        )
        print(ep, row["task"], len(h), flush=True)
    for entry in physics.values():
        for key, value in entry.items():
            if isinstance(value, np.ndarray) and not np.isfinite(value).all():
                require(not np.isnan(value).any(), "NaN model parameter")
                entry[key] = np.where(
                    np.isinf(value), np.where(value < 0, "-inf", "+inf"), value.astype(object)
                ).tolist()
    save(folder / "physics.json", physics)
    record["purpose"].update(
        hypothesis="Test 0.62 right hand gain against 1651 direct at identical reset, then XY-only adaptation on that new tape. No combined causal claim.",
        baseline_paths=[
            str(PARENT),
            str(DAY / "20261213_1417_simple_transfer_v1"),
            str(DAY / "20261213_1645_simple_transfer_v1"),
            str(T),
        ],
        planned_changes=[
            "only right hand command amplitude at try00. Only robot reset XY on subsequent trials"
        ],
        invariants=[
            "same controller, PD, asset state, hand/latent bytes, episode length and acceptance per pair"
        ],
        known_confounders=[
            "HUMANO articulated asset variants, clutter and camera rendering are local reconstructions",
            "no calibrated object/hand for OpenHLM, motion only",
            "no claims about real hardware or strategy transfer",
        ],
    )
    save(folder / "comparison_diff.json", record["purpose"])
    record["physics"].update(
        simulator_version=rt["versions"]["mujoco"],
        robot_and_hand="G1 29 + Dex3 on HUMANO XML",
        asset_and_initial_state_manifest="hashes.json + cases/*/profile.json and scene.xml",
        physics_parameters_manifest="physics.json",
        physics_dt_s=0.005,
        control_dt_s=0.02,
        pd_parameters=dict(names=BODY, kp=kps, kd=kds, hand=[1.5, 0.1]),
        action_permissions="PD only, reset XY only",
        safety_gates="no robot overlap, stop z<.47 (.415 cans) or up<.5 or nonfoot floor >.1 N, abort nonfinite/warnings",
        acceptance_source_and_hash={
            str(k): sha(k)
            for k in [HERE / "physics.py", HERE / "campaign.py", PACKAGE / "quality.py"]
        },
        acceptance_thresholds=dict(
            **LIMITS,
            hand_contact_N=0.1,
            contact_frames=2,
            end_speed=0.25,
            tail_frames=15,
            door="j1<-.16",
            oven="max(j1,j2)>1.4",
            faucet="abs(j0)>.7",
            trash="j0>.8",
            chair="forward >.8 m",
            cycle="closed <=.20 for 5 frames, then >=.80, both contacts",
            lid=">=.80",
            walk=">=3 to <=.35 m",
            can="require parent certified 1317 rules and matching full integration",
            body="motion only",
            exact_replay=True,
        ),
    )
    record["control"].update(
        stage_interfaces=[
            interface("direct", "mode0", "measured references + actual quaternion"),
            interface("reset adaptation", "fixed decoder", "current generated tape, XY changes"),
            interface(
                "archived certificate check", "fixed decoder", "exact historical replay only"
            ),
            interface("independent replay", "decoder", "exported tape from true initial"),
        ],
        actual_mode_log="cases/*/try*/result.json + replay.json",
    )
    record["pipeline"].update(
        entrypoint="multi/go recovery.py",
        ordered_steps=[
            "prepare and freeze",
            "direct then offsets",
            "separate process exact replay",
            "format + parquet replay and audit",
        ],
        source_snapshot_and_hashes="snapshot and hashes.json",
        git_commit_and_dirty_patch="full local snapshots",
        skill_versions_and_hashes=[
            {str(k): sha(k)}
            for k in SKILLS + [Path.home() / ".codex/skills/sonic-headless-render/SKILL.md"]
        ],
        planner_identity_and_prompt_hash="deterministic sources.py, no prompt",
        external_model_calls="none",
        original_actions_visible=True,
        feedback_and_reflection_rules="only full unsuccessful attempts considered for XY, first quality pass stops; no source latent in generation; historic tapes for replay only",
        allowed_retry_changes=["listed robot reset XY offsets in meters"],
    )
    record["budget"].update(
        attempts_per_case="up to 30 SIMPLE Teleop including baseline; 1 independent + 1 export replay",
        recovery_attempts=29,
        simulation_seconds_per_attempt="ticks*.02",
        feedback_calls=0,
    )
    record["metrics"].update(
        target_definition="task joints radians or distance and palm contact, trajectory tracking relative to submitted 36D pose, not static IK",
        sampling_and_alignment="post 50 Hz vs corresponding pre reference, contact 200 Hz, rows pre-control",
        tracking_error_definition="29 joints frame RMS rad, aggregate RMS P95 maximum last",
        endpoint_error_definition="last 15 frames, sustained gate, exact tolerances in physics.py",
        orientation_error_definition="root geodesic radians",
        base_drift_definition="XY L2 m vs nominal, cycle uses constant initial position",
        failure_truncation_rule="early stops report coverage only, no extrapolation",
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
    save(folder / "experiment.json", record)
    save(
        folder / "contract.sha256", {k: sha(folder / k) for k in ["experiment.json", "hashes.json"]}
    )
    verify_contract(folder)


MATCH = [
    "integration_sha",
    "token_sha",
    "hand_sha",
    "motor_sha",
    "trace_sha",
    "velocity_sha",
    "force_sha",
    "initial_sha",
    "steps",
    "wbc_sha",
    "physical",
    "quality",
    "accepted",
]


def replay(path):
    case = path.parent
    row = read(case / "profile.json")
    z = np.load(path / "commands.npz")
    a, r, s = simulate(
        model(case), row, z["initial"], z["hands"], np.load(case / "input.npz")["body"], z["tokens"]
    )
    old = read(path / "result.json")
    a["matched"] = {k: old[k] == a[k] for k in MATCH}
    a["exact"] = all(a["matched"].values())
    a["certified"] = a["exact"] and a["accepted"]
    save(path / "replay.json", a)
    require(a["exact"], "replay mismatch")


def job(case):
    t = time.monotonic()
    row = read(case / "profile.json")
    z = np.load(case / "input.npz")
    h = z["hands"]
    body = z["body"]
    m = model(case)
    tape = np.load(row["raw"])["tokens"] if "parent" in row else None
    selected = None
    best = None
    tried = 0
    for k, offset in enumerate(row["reset_xy_offsets"]):
        q = z["initial"]
        q[:2] += offset
        d = mj.MjData(m)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        path = case / f"try{k:02}"
        path.mkdir()
        save(
            path / "plan.json",
            dict(initial=q, offset=offset, parent="try00" if k else row.get("parent", "online")),
        )
        if robot_overlap(m, d):
            save(path / "invalid.json", dict(reason="robot overlap"))
            continue
        a, r, s = simulate(m, row, q, h, body, tape)
        tried += 1
        save(path / "result.json", a)
        print(case.name, k, a["status"], a["physical"], a.get("flags"), a.get("end"), flush=True)
        if a["status"] != "complete":
            if k == 0:
                break
            continue
        if k == 0:
            tape = r["token_state"]
        require(a["token_sha"] == digest(tape) and a["hand_sha"] == row["hand_sha"], "tape drift")
        if a["accepted"] or (best is None and (a["physical"] or row["task"] == "body")):
            best = path, q, r, s
            if a["accepted"]:
                break
    if best:
        path, q, r, s = best
        selected = path.name
        np.savez_compressed(path / "commands.npz", initial=q, hands=h, tokens=tape)
        np.savez_compressed(path / "start.npz", **s)
        np.savez_compressed(path / "frames.npz", **r)
        subprocess.run([sys.executable, "-B", __file__, "replay", str(path)], check=True)
    save(
        case / "done.json",
        dict(selected=selected, attempts=tried, wall_s=time.monotonic() - t, end=now()),
    )


def launch():
    folder = new_folder()
    print(folder, flush=True)
    t = time.monotonic()
    (folder / "started.txt").write_text(now())
    try:
        freeze(folder)

        def worker(row):
            case = folder / "cases" / row["name"]
            with (case / "run.log").open("x") as f:
                return subprocess.run(
                    [sys.executable, "-B", __file__, "job", str(case)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                ).returncode

        with ThreadPoolExecutor(3) as pool:
            status = list(pool.map(worker, read(folder / "experiment.json")["cases"]))
        verify_contract(folder)
        save(
            folder / "simulation.json", dict(end=now(), wall_s=time.monotonic() - t, status=status)
        )
        require(not any(status), "worker error")
    except BaseException:
        save(folder / "technical_error.json", dict(time=now(), stack=traceback.format_exc()))
        raise


if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch()
    else:
        p = Path(sys.argv[2])
        folder = p.parents[2] if sys.argv[1] == "replay" else p.parents[1]
        for name, h in read(folder / "contract.sha256").items():
            require(sha(folder / name) == h, name)
        if sys.argv[1] == "replay":
            replay(p)
        elif sys.argv[1] == "job":
            job(p)
