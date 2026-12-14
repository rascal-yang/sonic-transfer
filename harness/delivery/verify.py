"""Audit export under the frozen replay budget, directly from parquet and packaged XML."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
import admission
from campaign import MATCH
from dynamics import simulate
from gates import shape
from placement_review import released_on_cue
from sources import T

from sonic_transfer.common import digest, read, require, save, sha


def check(dest, item):
    root = dest / item["dataset"]
    idx = item["episode"]
    base = f"episode_{idx:06d}"
    path = Path(item["path"])
    profile = read(path.parent / "profile.json")
    result = read(path / "result.json")
    experiment = path.parents[2]
    for name, h in read(experiment / "contract.sha256").items():
        require(sha(experiment / name) == h, name)
    script = Path(__file__).resolve().parents[1] / "dynamics.py"
    require(sha(script) == read(experiment / "hashes.json")[str(script.resolve())], "physics drift")
    tab = pq.read_table(root / f"data/chunk-000/{base}.parquet")
    require(
        tab.schema.equals(
            pq.read_schema(T / "data/chunk-000/episode_000000.parquet"), check_metadata=True
        ),
        "schema",
    )

    def x(k):
        return np.stack(tab[k].to_numpy())

    meta = read(root / f"sonic/{base}_replay.json")
    cfg = json.loads(meta["environment_config"])
    xml = root / cfg["scene_xml"]
    require(sha(xml) == cfg["scene_sha256"], "scene changed")
    model = mj.MjModel.from_xml_path(str(xml))
    with np.load(root / meta["task_start_state"]) as z:
        start = dict(z)
    with np.load(root / f"sonic/{base}_end.npz") as z:
        end = dict(z)
    hands = x("action.wbc")[:, 29:].astype(meta["hand_dtype"])
    tokens = x("action.motion_token")
    n = len(tokens)
    require(
        digest(hands) == result["hand_sha"] and digest(tokens) == result["token_sha"], "bad command"
    )
    require(
        np.array_equal(
            hands.astype("f"), np.c_[x("teleop.left_hand_joints"), x("teleop.right_hand_joints")]
        ),
        "teleop hands",
    )
    require(
        np.all(x("sim.nq") == model.nq)
        and np.all(x("sim.nv") == model.nv)
        and np.all(x("frame_index") == np.arange(n))
        and np.allclose(x("timestamp"), np.arange(n) / 50),
        "layout",
    )
    require(
        np.all(x("sim.qpos")[:, model.nq :] == 0) and np.all(x("sim.qvel")[:, model.nv :] == 0),
        "padding",
    )
    # Fixed-tape branch ignores pose input. A static identity pose is used to exclude original references.
    dummy = np.zeros((n + 1, 36))
    dummy[:, 3] = 1
    a, r, s = simulate(model, profile, start["qpos"], hands, dummy, tokens)
    with np.load(path.parent / "reference.npz") as ref:
        deformation, flags = shape(model, ref["pose"], ref["measured"], r["qpos"])
    name = admission.frozen_policy(experiment)
    physical = name == admission.PHYSICAL
    require(admission.certified(result, read(path / "replay.json"), name), "replay certificate")
    require(deformation == result["deformation"] and (physical or not flags), "deformation")
    admission.apply(a, name)
    require(a["accepted"], "task failed on exported commands")
    if "resume_marker" in profile:
        from tools.review_marker import review as check_marker

        geometry = check_marker(model, r["qpos"], a)
        require(
            geometry == result["marker_geometry"] and (physical or not geometry["warnings"]), "marker opposition"
        )
    if "door_finger_weight" in profile:
        from tools.washer_refine import metrics as door_metrics

        with np.load(path.parent / "reference.npz") as ref:
            quality = door_metrics(model, ref, r["qpos"])
        require(quality == result["door_fidelity"] and (physical or not quality["flags"]), "door hands")
    if "washer_blend" in profile:
        from tools.washer_refine import metrics as washer_metrics

        with np.load(path.parent / "reference.npz") as ref:
            quality = washer_metrics(model, ref, r["qpos"])
        require(quality == result["washer_fidelity"] and (physical or not quality["flags"]), "washer hands")
    if profile.get("lane") == "mp_can":
        from mp_can import fidelity

        with np.load(path.parent / "reference.npz") as ref:
            quality = fidelity(model, ref, r["qpos"])
        require(
            quality == result["can_fidelity"]
            and (physical or not quality["flags"])
            and a["can_audit"] == result["can_audit"],
            "MP grip or shape mismatch",
        )
    if profile["task"] == "soap":
        require(
            a["soap"] == result["soap"] and not a["soap"]["warnings"], "soap support and release"
        )
    if profile["task"] == "basket":
        from retail import precision
        from tools.review_basket import posture

        inspection = posture(model, r["qpos"])
        require(inspection == result["basket_review"] and (physical or not inspection["warnings"]), "basket tilt")

        with np.load(path.parent / "reference.npz") as ref:
            scores = precision(model, ref, r["qpos"])
        if physical:
            a["flags"].extend(scores["flags"])
        require(
            a["basket"] == result["basket"]
            and scores == result["basket_fidelity"]
            and (physical or not scores["flags"]),
            "basket contact, support or source fidelity",
        )
    if profile["task"] == "faucet":
        require((physical or a["lever"]["passed"]) and a["lever"] == result["lever"], "lever contact")
    if "deposit_mm" in profile or "pitch_relief" in profile:
        from deposit import check_motion

        evidence = check_motion(model, profile, r["qpos"])
        require(evidence == result["support_audit"] and not evidence["flags"], "support motion")
    if "pad_gain" in profile or "pitch_relief" in profile:
        from openhlm_pad import fidelity

        with np.load(path.parent / "reference.npz") as ref:
            scores = fidelity(model, ref, r["qpos"])
        require(scores == result["pad_fidelity"] and not scores["violations"], "pad wrist/arm")
    if profile["task"] == "redcan":
        require(
            profile["proxy"] and a["redcan"] == result["redcan"] and not a["redcan"]["warnings"],
            "redcan review",
        )
    if "handle_phase" in result:
        from tools.review_warehouse import phase

        with np.load(path.parent / "reference.npz") as ref:
            quality = phase(model, r["qpos"], hands, ref["measured"])
            require(quality == result["handle_phase"] and (physical or not quality["warnings"]), "handle phase")
    if "original_horizon" in result:
        require(a["original_horizon"] == result["original_horizon"], "hold prefix changed")
    if profile["task"] == "warehouse":
        require(
            a["warehouse"] == result["warehouse"] and (physical or not a["warehouse"]["warnings"]),
            "door phase mismatch",
        )
    if physical:
        a["flags"].extend(flags)
        a["quality"] = not a["flags"]
        require(a["flags"] == result["flags"], "quality diagnostic drift")
        require(meta["admission"] == name and meta["accepted"] and meta["result"]["final_success"],
                "exported admission mismatch")
    require(all(a[k] == result[k] for k in MATCH), "physics mismatch")
    require(released_on_cue(profile, a), "early slip or no verified release over bin")
    require(
        set(start) == set(s) and all(np.array_equal(start[k], s[k]) for k in s), "start history"
    )
    require(
        np.array_equal(r["qpos"][:-1], x("sim.qpos")[:, : model.nq])
        and np.array_equal(r["qvel"][:-1], x("sim.qvel")[:, : model.nv]),
        "state mismatch",
    )
    require(
        np.array_equal(r["times"][:-1], x("sim.time"))
        and np.array_equal(r["decoder_target_action"], x("action.wbc")[:, :29]),
        "WBC timing",
    )
    require(
        np.array_equal(r["qpos"][-1], end["qpos"])
        and np.array_equal(r["qvel"][-1], end["qvel"])
        and r["times"][-1] == end["sim_time"],
        "terminal state",
    )
    with np.load(root / f"sonic/{base}.npz") as trace:
        for k in ["decoder_obs", "decoder_raw_action", "decoder_target_action", "token_state"]:
            require(np.array_equal(r[k], trace[k]), k)
    return dict(
        dataset=item["dataset"],
        episode=idx,
        experiment=experiment.name,
        frames=n,
        steps=a["steps"],
        start=a["started_at"],
        end=a["ended_at"],
        replay_s=a["simulation_wall_s"],
        loaded=a["loaded"],
        integration=a["integration_sha"],
        match=True,
        accepted=a["accepted"],
        admission=name,
        physical=a["physical"],
    )


import time, datetime, subprocess, traceback, shutil
from campaign import verify_contract, interface
from sonic_transfer.common import ROOT, TZ, now
from sonic_transfer.records import CHECK, WRAPPER, CAP

HERE = Path(__file__).resolve().parent


def roundtrip(dest):
    t = time.monotonic()
    started = now()
    stamp = datetime.datetime.now(TZ)
    parent = ROOT / "experiments" / stamp.strftime("%Y-%m/%d")
    parent.mkdir(parents=True, exist_ok=True)
    name = stamp.strftime("%Y%m%d_%H%M_replay_v22_check")
    for i in range(1, 1000):
        folder = parent / (name if i == 1 else name + f"_{i:02}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(name)
    print(folder, flush=True)
    try:
        (folder / "started.txt").write_text(started)
        index = read(dest / "index.json")
        review = (dest / "review_only.json").is_file()
        split = "review" if review else "train"
        if review:
            require(
                read(dest / "review_only.json")["training_allowed"] is False
                and not (dest / "train").exists(),
                "review isolation",
            )
        require(
            index
            and len(read(dest / "native_reader.json")) == len(index)
            and all(
                x["split"] == split
                and x["dataset"].startswith(split + "/external/")
                and (dest / x["dataset"]).resolve().is_relative_to((dest / split).resolve())
                and bool(x.get("proxy")) == review
                and bool(read(Path(x["path"]).parent / "profile.json").get("proxy")) == review
                for x in index
            ),
            "manifest",
        )
        root = Path(index[0]["path"]).parents[2]
        policy = admission.frozen_policy(root)
        if policy == admission.PHYSICAL:
            require(not review and len(index) == 1, "physical campaign requires one real source")
        rt = folder / "runtime.json"
        subprocess.run(
            [str(WRAPPER), str(CHECK), "--load-models", "--out", str(rt)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        require(read(rt) == read(root / "runtime.json"), "runtime drift")
        frozen = read(root / "hashes.json")
        for k, h in read(root / "contract.sha256").items():
            require(sha(root / k) == h, k)
        files = [
            rt,
            WRAPPER,
            CHECK,
            root / "physics.json",
            root / "experiment.json",
            root / "contract.sha256",
            root / "hashes.json",
            root / "execution_audit.json",
            CAP / "docs/experiment-record.template.json",
            Path.home() / ".codex/skills/sonic-headless-render/SKILL.md",
        ]
        for p, h in frozen.items():
            p = Path(p)
            if (
                p.is_relative_to(root)
                or p.suffix in [".onnx", ".yaml"]
                or p.name
                in [
                    "admission.py",
                    "simple_turn.py",
                    "washer_refine.py",
                    "retail.py",
                    "review_basket.py",
                    "precision.py",
                    "bag.py",
                    "openhlm.py",
                    "openhlm_pad.py",
                    "deposit.py",
                    "contact_quality.py",
                    "gates.py",
                    "dynamics.py",
                    "simulation.py",
                    "quality.py",
                    "common.py",
                    "campaign.py",
                    "sources.py",
                    "encoding.py",
                ]
                or "HUMANO/src/humano/mt" in str(p)
            ):
                require(sha(p) == h, str(p))
                files.append(p)
        for p in [
            *HERE.glob("*.py"),
            HERE.parent / "bag.py",
            HERE.parent / "hiw_intake.py",
            HERE.parent / "step_path.py",
            HERE / "go",
            HERE.parent / "adapters.py",
            HERE.parent.parent / "multi/check_v22.py",
            HERE.parent.parent / "multi/export_v22.py",
            HERE.parent.parent / "multi/vision.py",
        ]:
            d = folder / "snapshot" / p.relative_to(ROOT)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, d)
            files.extend([p, d])
        for x in index:
            p = Path(x["path"])
            require(
                p.parents[2] == root
                and read(p / "replay.json")["certified"]
                and read(p.parent / "done.json")["selected"] == p.name,
                "unverified source",
            )
            files.extend([p / "result.json", p / "replay.json", p.parent / "done.json"])
        meta = read(CAP / "docs/experiment-record.template.json")
        meta.update(read(root / "experiment.json"))
        meta.update(experiment_id=folder.name, created_at=started, cases=index)
        meta["purpose"].update(
            hypothesis="Verify native task outcome, exact states and diagnostics from serialized v2.2 commands.",
            baseline_paths=[str(root)],
            planned_changes=[
                "only command storage, use packaged scene and initial snapshot, no pose fed to decoder"
            ],
        )
        if review:
            meta["purpose"]["planned_changes"].append(
                "Published only under review_v22, never training. Proxy geometry and hand adaptation as recorded in the source experiment."
            )
        if any(x.get("source_lane") == "trash" for x in index):
            meta["purpose"]["planned_changes"].append(
                "Publication only: require opposing digits over bin in all 20 ticks before WBC opening, last opposition at release-1 to release+9. Physical and motion gates remain unchanged."
            )
        meta["physics"].update(
            asset_and_initial_state_manifest="hashes.json, packaged scenes and sonic start files",
            physics_parameters_manifest=str(root / "physics.json"),
        )
        meta["physics"]["acceptance_source_and_hash"] = {
            str(p): sha(p)
            for p in [
                HERE / "verify.py",
                HERE / "placement_review.py",
                HERE.parent / "admission.py",
                HERE.parent / "bag.py",
                HERE.parent / "gates.py",
                HERE.parent / "dynamics.py",
                HERE.parent / "simple_turn.py",
                HERE.parent / "soap.py",
            ]
        }
        meta["control"].update(
            stage_interfaces=[
                interface(
                    "parquet",
                    "fixed SONIC 1.0 decoder",
                    "exported 64D latent and 14 WBC hand targets",
                )
            ],
            actual_mode_log="results.jsonl",
        )
        meta["budget"].update(
            attempts_per_case=1,
            recovery_attempts=0,
            simulation_seconds_per_attempt="frames*.02",
            feedback_calls=0,
        )
        clock = read(root / "experiment.json")["budget"].get("trajectory")
        if clock:
            require(len(index) == 1 and time.monotonic() < clock["deadline"], "trajectory budget")
            meta["budget"]["trajectory"] = clock
        meta["pipeline"].update(
            entrypoint="delivery/go verify.py " + str(dest),
            ordered_steps=[
                "freeze",
                "parquet replay from fresh initial",
                "check every pre-state, endpoint, integration and quality",
                "publish verified copy",
            ],
            original_actions_visible=False,
            planner_identity_and_prompt_hash="no planning",
            allowed_retry_changes=[],
            feedback_and_reflection_rules="no retries",
            source_snapshot_and_hashes="snapshot, hashes.json, baseline snapshot",
            skill_versions_and_hashes=meta["pipeline"]["skill_versions_and_hashes"]
            + [{str(files[9]): sha(files[9])}],
        )
        meta["execution"].update(results_path="results.jsonl")
        meta["metrics"].update(
            target_definition="same fidelity metrics post hoc, no pose command or IK. Compare integration, motors and every row exactly."
        )
        save(folder / "comparison_diff.json", meta["purpose"])
        meta["preflight"].update(
            evidence_paths=["runtime.json", "hashes.json", str(root / "physics.json")]
        )
        files.append(folder / "comparison_diff.json")
        files.extend(p for p in dest.rglob("*") if p.is_file())
        save(folder / "hashes.json", {str(p): sha(p) for p in set(files)})
        save(folder / "experiment.json", meta)
        save(
            folder / "contract.sha256",
            {k: sha(folder / k) for k in ["hashes.json", "experiment.json"]},
        )
        verify_contract(folder)
        t1 = time.monotonic()
        results = []
        with (folder / "results.jsonl").open("x") as f:
            for item in index:
                z = check(dest, item)
                z["mode"] = "SONIC 1.0 exact decoder replay"
                results.append(z)
                f.write(json.dumps(z) + "\n")
                f.flush()
        verify_contract(folder)
        require(
            len(results) == len(index) and all(r["match"] and r["accepted"] for r in results),
            "roundtrip",
        )
        prefix = "review_v22_" if review else "flywheel_v22_"
        if policy == admission.PHYSICAL:
            prefix = "physical_v22_"
        out = ROOT / "exports" / (prefix + root.name.removesuffix("_humano_replay"))
        require(not out.exists(), "duplicate")
        tmp = out.with_name("." + out.name + ".partial")
        shutil.copytree(dest, tmp)
        digest_map = {str(p.relative_to(dest)): sha(p) for p in dest.rglob("*") if p.is_file()}
        require(
            digest_map == {str(p.relative_to(tmp)): sha(p) for p in tmp.rglob("*") if p.is_file()},
            "package mismatch",
        )
        save(
            tmp / "verification.json",
            dict(experiment=str(folder), files=digest_map, results=results),
        )
        end = now()
        wall = time.monotonic() - t
        sim = sum(r["replay_s"] for r in results)
        save(
            folder / "timing.json",
            dict(
                start=started,
                end=end,
                planning_s=0,
                preflight_s=t1 - t,
                simulation_s=sim,
                rendering_s=0,
                total_s=wall,
            ),
        )
        save(
            folder / "execution_audit.json", dict(passed=True, published=str(out), results=results)
        )
        (folder / "REPORT.md").write_text(
            f"# {folder.name}\n\n{split} 分区。{started} 至 {end}，预检 {t1 - t:.2f} 秒，模拟 {sim:.2f} 秒，规划与渲染 0 秒，总计 {wall:.2f} 秒。\n\n基线 {root.name}。HUMANO G1 Dex3，SONIC 1.0 CPU，ORT 1.23.2，TRT 10.13.0.35。按 v2.2 导出指令从真实初态重放。流程和验收版本见 experiment.json、hashes.json。按 {policy} 复核全量状态、控制和任务结果，形变记录一致，复验通过 {len(results)}/{len(index)} 个场景。\n\n{out}\n"
        )
        if clock:
            require(time.monotonic() < clock["deadline"], "trajectory expired before publication")
        tmp.rename(out)
        print(out, flush=True)
    except BaseException:
        save(folder / "technical_error.json", dict(end=now(), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    roundtrip(Path(sys.argv[1]).resolve())
