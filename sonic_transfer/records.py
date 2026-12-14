"""Freeze all simulation inputs, models, code, rules and budgets before integration."""

import datetime
import platform
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from humano.mt.sonic.policy_parameters import kds, kps

from .common import (
    BASELINE,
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
from .planning import ROLLS
from .quality import LIMITS
from .source import model, prepare

PACKAGE = Path(__file__).resolve().parent
FIXTURE = PACKAGE / "baseline.json"
CAP = ROOT / "cap-sim"
WRAPPER = CAP / "scripts/humano_python.sh"
CHECK = CAP / "scripts/check_humano_runtime.py"
SKILLS = list((ROOT / ".agents/skills").glob("*/SKILL.md"))


def new_folder():
    stamp = datetime.datetime.now(TZ)
    parent = ROOT / "experiments" / stamp.strftime("%Y-%m/%d")
    parent.mkdir(parents=True, exist_ok=True)
    name = stamp.strftime("%Y%m%d_%H%M_simple_transfer_v1")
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


def freeze(folder, inputs, episodes, rounds=None):
    require(__debug__ and not (folder / "experiment.json").exists(), "Requires fresh experiment")
    created = now()
    meta = read(FIXTURE)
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
        render_device="unused",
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
    for ep in episodes:
        known = meta["cases"].get(str(ep), {})
        sources = {
            k: sha(inputs / k) for k in ("info.json", f"{ep}.json", f"episode_{ep:06d}.parquet")
        }
        regression = bool(
            known and sources == known["inputs"] and rounds in (None, known["dls_rounds"])
        )
        n = rounds if rounds is not None else known.get("dls_rounds", 3)
        case = folder / "cases" / str(ep)
        s = prepare(inputs, ep, case)
        s.update(
            dls_rounds=n,
            regression=regression,
            source_files=sources,
            original_dir=str(inputs),
            final_tail=150,
        )
        record["cases"].append(s)
        m = model(case)
        require(
            m.nu == 43 and np.isclose(m.body("target").mass[0], 0.1),
            "Unexpected target or actuator layout",
        )
        physics[ep] = {
            k: getattr(m, k)
            for k in (
                "body_mass",
                "body_inertia",
                "geom_friction",
                "geom_solref",
                "dof_damping",
                "actuator_ctrlrange",
                "jnt_range",
            )
        }
        physics[ep].update(
            dt=m.opt.timestep,
            gravity=m.opt.gravity,
            iterations=m.opt.iterations,
            integrator=int(m.opt.integrator),
        )
        files.extend([inputs / k for k in sources])
        files.extend(case.iterdir())
        files.extend(Path(e.get("file")) for e in ET.parse(case / "scene.xml").iter("mesh"))
    save(folder / "physics.json", physics)
    record["purpose"].update(
        hypothesis="Modular reconstruction of the 1317 retargeting pipeline preserves execution and acceptance for matched fixtures. Other inputs exploratory.",
        baseline_paths=[str(BASELINE), str(FIXTURE)],
        planned_changes=[
            "recompute selected calibration path from raw MP inputs, refactor into package; omit unrelated historical tuning sweeps"
        ],
        invariants=[
            "physics",
            "control",
            "final roll search and G order",
            "quality and exact replay",
        ],
        known_confounders=[
            "foot odometry estimates",
            "episode-specific calibration",
            "object XY adapted",
            "no task strategy claim",
        ],
    )
    save(
        folder / "comparison_diff.json",
        dict(
            **record["purpose"],
            regression_episodes=[s["ep"] for s in record["cases"] if s["regression"]],
        ),
    )
    record["physics"].update(
        simulator_version=rt["versions"]["mujoco"],
        robot_and_hand="G1 29 + Dex3 x2 HUMANO g1_sonic XML",
        asset_and_initial_state_manifest="hashes.json + cases/*/source.json; derived XY in plan.json",
        physics_parameters_manifest="physics.json",
        physics_dt_s=0.005,
        control_dt_s=0.02,
        pd_parameters=dict(names=BODY, kp=kps, kd=kds, hand=[1.5, 0.1]),
        action_permissions="body and finger torques only; reset target XY before G",
        safety_gates="no robot overlap; abort nonfinite or warnings; fall if pelvis z<.415 or up<.5 or nonfoot floor>1 N",
        acceptance_source_and_hash={
            k: sha(PACKAGE / k)
            for k in ["quality.py", "simulation.py", "evidence.py", "pipeline.py"]
        },
        acceptance_thresholds=dict(
            **LIMITS,
            native_m=0.018,
            lift_m=0.02,
            hold_frames=100,
            opposition="12/25 and 40/50 >.2N",
            slip_m=0.0075,
            final_m_s=0.04,
            final_rad_s=0.5,
            left_target_N=0.1,
            contact_filter_N=0.1,
            exact_replay=True,
        ),
    )
    record["control"].update(
        stage_interfaces=[
            interface(
                "calibration", "online mode0", "MP + iterative measured DLS, G6 template", True
            ),
            interface(
                "online", "online mode0", "calibrated pose + shoulder roll and finger ramps", True
            ),
            interface("G", "decoder only", "current attempt latent and hand unchanged"),
            interface("certification", "decoder only", "candidate commands, independent process"),
        ],
        actual_mode_log="cases/*/*/{result,replay}.json",
    )
    record["pipeline"].update(
        entrypoint="run.sh run",
        ordered_steps=[
            "prepare",
            "freeze",
            "calibration",
            "online",
            "G on failure",
            "certification",
            "audit",
        ],
        source_snapshot_and_hashes="snapshot/ and hashes.json",
        git_commit_and_dirty_patch="full local snapshots",
        skill_versions_and_hashes=[{str(k): sha(k)} for k in SKILLS],
        planner_identity_and_prompt_hash="deterministic planning.py, no prompt",
        external_model_calls="none",
        original_actions_visible=True,
        feedback_and_reflection_rules="DLS from executed qpos/tips, median wrist-frame contact transfer",
        allowed_retry_changes=[dict(roll_rad=ROLLS), "G center, source, eight 1cm neighbors"],
    )
    record["budget"].update(
        attempts_per_case="DLS rounds + 2 calibration, 33 search, 1 independent replay",
        recovery_attempts=32,
        simulation_seconds_per_attempt="0.02*(n+115 calibration or n+215 full)",
        feedback_calls="at most 3 DLS updates and 3 G projections",
    )
    record["metrics"].update(
        target_definition="source FK wrist and estimated root; joints vs adjusted pose",
        sampling_and_alignment="50Hz poststate aligned after 65 prep; forces 200Hz",
        tracking_error_definition="Euclidean wrist m, RMS over joints rad, report RMS P95 peak endpoint; no static IK score",
        endpoint_error_definition="last available common source frame, lift dz from first poststate",
        orientation_error_definition="relative rotation geodesic radians",
        base_drift_definition="horizontal L2 m vs foot odometry",
        failure_truncation_rule="only covered frames; no extrapolation",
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
        results_path="cases/*/*/result.json",
    )
    files.extend(folder / k for k in ["physics.json", "comparison_diff.json", "runtime.json"])
    save(folder / "hashes.json", {str(k): sha(k) for k in sorted(set(files))})
    save(folder / "experiment.json", record)
    save(
        folder / "contract.sha256", {k: sha(folder / k) for k in ["experiment.json", "hashes.json"]}
    )
    verify_contract(folder)
