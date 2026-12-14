"""Write real pre-control frames in the HUMANO v2.2 training layout."""

import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sources import T
from vision import render_case

from sonic_transfer.common import (
    BODY,
    CONFIG,
    DEC,
    HAND,
    NET,
    digest,
    indices,
    read,
    require,
    rot,
    save,
    sha,
)
from sonic_transfer.source import model

NAMES = dict(
    can="TableChipsCanPick",
    cycle="CloseThenOpenToiletLid",
    lid="OpenToiletLid",
    walk="ApproachToilet",
    body="OpenHLMBodyTracking",
    oven="OpenOven",
    faucet="OpenFaucet",
    trash_can="OpenTrashCan",
    office_chair="PushOfficeChair",
    door="CloseDoor",
)
SCHEMA = pq.read_schema(T / "data/chunk-000/episode_000000.parquet")


def numeric_stats(a):
    v = np.asarray(a, dtype=float).reshape(len(a), -1)

    def calc(x):
        return {
            "min": x.min(0),
            "max": x.max(0),
            "mean": x.mean(0),
            "std": x.std(0),
            **dict(
                zip(
                    ("q01", "q10", "q50", "q90", "q99"),
                    np.quantile(x, [0.01, 0.1, 0.5, 0.9, 0.99], axis=0),
                )
            ),
        }

    return dict(**calc(v), count=[len(v)])


def lines(p, rows):
    with p.open("x") as f:
        for r in rows:
            f.write(
                json.dumps(
                    r,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=lambda x: x.tolist(),
                    separators=(",", ":"),
                )
                + "\n"
            )


def publish_episode(base, idx, offset, path):
    case = path.parent
    experiment = path.parents[2]
    row = read(case / "profile.json")
    a = read(path / "result.json")
    b = read(path / "replay.json")
    require(
        b["exact"] and all(b["matched"].values()) and b["certified"] == a["accepted"],
        "Certificate mismatch",
    )
    render_case(path)
    prefix = f"episode_{idx:06d}"
    p = base / "sonic" / prefix
    z = dict(np.load(path / "frames.npz"))
    commands = dict(np.load(path / "commands.npz"))
    q = z["qpos"][:-1]
    v = z["qvel"][:-1]
    n = len(q)
    h = commands["hands"]
    require(
        n == row["ticks"]
        and digest(h) == a["hand_sha"]
        and digest(z["token_state"]) == a["token_sha"]
        and digest(z["qpos"]) == a["trace_sha"]
        and digest(z["qvel"]) == a["velocity_sha"],
        "Trace hash",
    )
    m = model(case)
    # State uses index / middle / thumb. Hardware hand commands use thumb / index / middle.
    body = indices(m, BODY)
    hand = indices(m, HAND).reshape(2, 7)[:, [3, 4, 5, 6, 0, 1, 2]]
    order = np.r_[body[:22], hand[0], body[22:], hand[1]]
    require(m.nq <= 4096 and m.nv <= 4096, "state too large")
    frames = np.arange(n, dtype=np.int64)
    run_id = int(a["integration_sha"][:15], 16)
    arrays = {
        "observation.state": q[:, order].astype("f").astype(float),
        "action.wbc": np.c_[z["decoder_target_action"], h],
        "observation.root_orientation": q[:, 3:7],
        "observation.projected_gravity": rot(q[:, 3:7]).inv().apply([0, 0, -1]),
        "action.motion_token": z["token_state"],
        "sonic_run_id": np.full(n, run_id, dtype=np.int64),
        "sonic_tick": frames + 1,
        "robot_state_seq": 4 * frames,
        "teleop.left_hand_joints": h[:, :7].astype("f"),
        "teleop.right_hand_joints": h[:, 7:].astype("f"),
        "hand_type": ["dex3"] * n,
        "sim.time": z["times"][:-1],
        "sim.nq": np.full(n, m.nq),
        "sim.nv": np.full(n, m.nv),
        "sim.qpos": np.pad(q, ((0, 0), (0, 4096 - m.nq))),
        "sim.qvel": np.pad(v, ((0, 0), (0, 4096 - m.nv))),
        "timestamp": (frames / 50).astype("f"),
        "frame_index": frames,
        "episode_index": np.full(n, idx),
        "index": frames + offset,
        "task_index": np.zeros(n, dtype=np.int64),
    }
    columns = []
    stats = {}
    for field in SCHEMA:
        key = field.name
        x = arrays[key]
        if key != "hand_type":
            length = {"sim.qpos": m.nq, "sim.qvel": m.nv}.get(key)
            stats[key] = numeric_stats(x if not length else x[:, :length])
            if length:
                for stat in stats[key]:
                    if stat != "count":
                        stats[key][stat] = np.pad(stats[key][stat], (0, 4096 - length))
        if pa.types.is_list(field.type):
            columns.append(
                pa.ListArray.from_arrays(
                    np.arange(n + 1, dtype=np.int32) * x.shape[1],
                    pa.array(x.ravel(), type=field.type.value_type),
                )
            )
        else:
            columns.append(pa.array(x, type=field.type))
    table = pa.Table.from_arrays(columns, schema=SCHEMA)
    pq.write_table(table, base / "data/chunk-000" / f"{prefix}.parquet", compression="zstd")
    shutil.copyfile(path / "start.npz", str(p) + "_start.npz")
    np.savez_compressed(
        str(p) + "_end.npz",
        sim_time=z["times"][-1],
        qpos=z["qpos"][-1],
        qvel=z["qvel"][-1],
        last_token_duration_s=0.02,
        recorded_tokens=n,
        env_step_dt=0.005,
        termination_reason="recording_ended",
    )
    traces = {
        k: z[k]
        for k in (
            "token_state",
            "decoder_obs",
            "decoder_raw_action",
            "decoder_target_action",
            "encoder_obs",
            "encoder_obs_valid",
        )
    }
    for k in ("token_state", "decoder_obs", "decoder_raw_action", "decoder_target_action"):
        traces[k + "_valid"] = np.ones(n, bool)
    np.savez_compressed(
        str(p) + ".npz",
        **traces,
        **{k: arrays[k] for k in ["robot_state_seq", "sonic_run_id", "sonic_tick"]},
        command_executed=np.ones(n, bool),
        ros_timestamp=z["times"][:-1],
        pose_frame_index=np.full(n, -1),
        control_phase=np.full(n, "recorded tokens / SONIC motors"),
        schema="sonic_control_trace_v1",
    )
    target = base / f"videos/chunk-000/observation.images.ego_view/{prefix}.mp4"
    shutil.copyfile(path / "ego.mp4", target)
    require(sha(target) == read(path / "video.json")["sha256"], "video mismatch")
    # Keep actual XML and all external mesh dependencies in a relocatable shared pool.
    from xml.etree import ElementTree as ET

    xml = ET.parse(case / "scene.xml")
    for obj in xml.iter():
        if obj.tag not in ("mesh", "texture") or "file" not in obj.attrib:
            continue
        original = Path(obj.get("file"))
        key = sha(original) + original.suffix
        pool = base.parents[2] / "assets" / key
        if not pool.exists():
            shutil.copyfile(original, pool)
        require(sha(pool) == key.split(".")[0], "asset mismatch")
        obj.set("file", os.path.relpath(pool, base / "scenes"))
    xmlpath = base / "scenes" / f"{prefix}.xml"
    xml.write(xmlpath)
    config = dict(
        uid=base.name,
        dr_cfgs={},
        dr_state_dict={
            "spatial": {
                "g1_sonic": {"position": q[0, :3].tolist(), "quaternion": q[0, 3:7].tolist()}
            },
            "scene": None,
        },
        layout={"mjcf": str(xmlpath.relative_to(base))},
        label=row["task"],
        description=row["instruction"],
        robot_cfg={"uid": "g1_sonic"},
        metadata=dict(physics_dt=0.005, control_hz=200, token_hz=50, split=base.parents[1].name),
        sensor_cfgs={
            "head_stereo": dict(mount="eye_in_head", width=640, height=360, fov=np.deg2rad(110.0))
        },
        scene_xml=str(xmlpath.relative_to(base)),
        scene_sha256=sha(xmlpath),
        initial_state=f"sonic/{prefix}_start.npz",
        external_task=True,
    )
    env = json.dumps(config, ensure_ascii=False)
    result = dict(
        mode="sonic_direct",
        warmup_token=None,
        birth_root_xyz=q[0, :3],
        wbc_end_s=0.0,
        sonic_inference_start_s=0.0,
        sonic_motor_start_s=0.0,
        recorded_token_start_s=0.0,
        recorded_tokens_consumed=n,
        recorded_token_count=n,
        tail_replay_protocol="complete_terminal_token_period_v1",
        token_start_root_xyz=q[0, :3],
        final_root_xyz=z["qpos"][-1, :3],
        source_last_token_duration_steps=4,
        last_token_duration_s=0.02,
        last_token_duration_steps=4,
        recorded_token_physics_steps=4 * n,
        recorded_token_control_steps=4 * n,
        physics_dt=0.005,
        control_dt=0.005,
        physics_substeps_per_control=1,
        terminal_padding_steps=0,
        pre_token_root_xy_m=[0.0, 0.0],
        final_success=a["physical"],
        first_success_token=None,
        fall_detected=False,
        fall_reasons=[],
        accepted=a["accepted"],
        output_episode_index=idx,
    )
    replay = dict(
        source_episode_index=row["episode"],
        source_dataset=row["source"],
        batch=experiment.name,
        source_token_count=n,
        tail_limit=0,
        source=str(path),
        environment_config=env,
        mode="sonic_direct",
        warmup_token=None,
        warmup_token_values=[],
        wbc_steps=0,
        setup_steps=0,
        physics_dt=0.005,
        control_dt=0.005,
        steps_per_token=4,
        birth_root_z=q[0, 2],
        decoder_model=str(NET / DEC),
        observation_config=str(CONFIG),
        provider="cpu",
        initialization_protocol="true_initial_repeat_10",
        tail_replay_protocol=result["tail_replay_protocol"],
        accepted=a["accepted"],
        row_timing="pre_control",
        fps=50,
        warmup_training_rows=0,
        result=result,
        output_episode_index=idx,
        task_start_state=f"sonic/{prefix}_start.npz",
        hand_dtype=h.dtype.str,
        lossless_hand_source="action.wbc[29:43]",
        actual_interface=a["mode"],
        quality=a["quality"],
        flags=a["flags"],
        metrics=a["metrics"],
    )
    if "admission" in a:
        replay["admission"] = a["admission"]
        replay["strict_precheck"] = a["strict_precheck"]
    save(str(p) + "_replay.json", replay)
    episode = dict(
        episode_index=idx,
        tasks=[row["instruction"]],
        length=n,
        environment_config=env,
        sonic_replay=replay,
        curated_provenance=dict(
            source=row["source"],
            source_id=row["name"],
            experiment_id=experiment.name,
            path=str(path),
            sha=row["raw_sha"],
            offset=read(path / "plan.json")["offset"],
            source_lane=row.get("lane"),
            proxy=bool(row.get("proxy")),
            render="MuJoCo head, reconstruction, no Isaac textures",
        ),
        supplement_visual_seed=None,
    )
    return episode, dict(episode_index=idx, stats=stats)


def export(dest, experiments):
    dest.mkdir(parents=True)
    (dest / "assets").mkdir()
    groups = defaultdict(list)
    for root in experiments:
        require(not any(read(root / "simulation.json")["status"]), "Incomplete simulation")
        for done in sorted(root.glob("cases/*/done.json")):
            name = read(done)["selected"]
            if not name:
                continue
            path = done.parent / name
            r = read(done.parent / "profile.json")
            split = (
                "train"
                if read(path / "replay.json")["certified"]
                else "motion_only"
                if r["task"] == "body"
                else "review"
            )
            if r.get("proxy"):
                require(split == "train", "unverified proxy")
                split = "review"
            groups[split, r["task"]].append(path)
    index = []
    for (split, task), paths in sorted(groups.items()):
        base = dest / split / "external" / ("G1Wholebody" + NAMES[task] + "Teleop")
        for d in [
            "meta",
            "sonic",
            "videos/chunk-000/observation.images.ego_view",
            "data/chunk-000",
            "scenes",
        ]:
            (base / d).mkdir(parents=True)
        episodes = []
        stats = []
        n = 0
        for i, path in enumerate(paths):
            e, s = publish_episode(base, i, n, path)
            episodes.append(e)
            stats.append(s)
            n += e["length"]
            index.append(
                dict(
                    dataset=str(base.relative_to(dest)),
                    episode=i,
                    split=split,
                    task=task,
                    frames=e["length"],
                    **e["curated_provenance"],
                )
            )
            print(split, task, i, e["length"], flush=True)
        info = read(T / "meta/info.json")
        info.update(
            total_episodes=len(paths),
            total_frames=n,
            total_videos=len(paths),
            total_tasks=1,
            total_chunks=1,
            splits={split: f"0:{len(paths)}"},
        )
        save(base / "meta/info.json", info)
        shutil.copyfile(T / "meta/modality.json", base / "meta/modality.json")
        lines(base / "meta/episodes.jsonl", episodes)
        lines(base / "meta/episodes_stats.jsonl", stats)
        require(len(set(e["tasks"][0] for e in episodes)) == 1, "Inconsistent tasks")
        lines(base / "meta/tasks.jsonl", [dict(task_index=0, task=episodes[0]["tasks"][0])])
    save(dest / "index.json", index)


if __name__ == "__main__":
    export(Path(sys.argv[1]), [Path(k) for k in sys.argv[2:]])
