"""Audit export under the frozen replay budget, directly from parquet and packaged XML."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from campaign import MATCH
from physics import simulate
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
    script = Path(__file__).with_name("physics.py")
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
    require(all(a[k] == result[k] for k in MATCH), "physics mismatch")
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
    )


def native(dest):
    from humano.datasets.lerobot import (
        _load_dataset,
        _load_episode_dataframe,
        _validate_episode_videos,
    )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    checks = []
    for info in sorted(dest.glob("*/*/*/meta/info.json")):
        root = info.parents[1]
        src = _load_dataset(root)
        ds = LeRobotDataset("local/" + root.name, root=root, video_backend="pyav")
        require(len(ds) == src.info["total_frames"], "frame total")
        offset = 0
        for i, e in enumerate(src.episodes):
            df = _load_episode_dataframe(src, i, e)
            _validate_episode_videos(src, i, len(df))
            require(np.array_equal(df["index"], offset + np.arange(len(df))), "episode index")
            for j in (0, len(df) // 2, len(df) - 1):
                row = ds[offset + j]
                require(
                    row["observation.images.ego_view"].shape == (3, 360, 640)
                    and row["action.motion_token"].shape == (64,)
                    and int(row["episode_index"]) == i,
                    "sample",
                )
            checks.append(dict(dataset=str(root.relative_to(dest)), episode=i, frames=len(df)))
            offset += len(df)
            print(checks[-1], flush=True)
    save(dest / "native_reader.json", checks)


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2:
        native(dest)
    else:
        out = dest / "replay_validation.jsonl"
        with out.open("x") as f:
            for item in read(dest / "index.json"):
                z = check(dest, item)
                f.write(json.dumps(z) + "\n")
                f.flush()
                print(z["dataset"], z["episode"], flush=True)
