"""HUMANO head frame; no additional physics advancement. Validate the decoded stream."""

import time, subprocess, json
import mujoco as mj
import numpy as np

from sonic_transfer.common import require, sha, now
from sonic_transfer.source import model
from pathlib import Path


def video(scene, states, out):
    t = time.monotonic()
    start = now()
    m = model(scene)
    d = mj.MjData(m)
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 360
    m.vis.quality.offsamples = 1
    m.vis.map.znear = 0.025 / m.stat.extent
    m.vis.map.zfar = 14 / m.stat.extent
    m.vis.global_.fovy = np.rad2deg(2 * np.arctan(np.tan(np.deg2rad(55)) * 360 / 640))
    m.vis.headlight.ambient[:] = 0.35
    m.vis.headlight.diffuse[:] = 0.45
    if m.nq == 51:
        for k, b in enumerate(m.geom_bodyid):
            if m.body_rootid[b] == m.body("pelvis").id:
                continue
            name = m.body(b).name
            color = (
                [0.18, 0.47, 0.63]
                if "1_2_0" in name and name.startswith("crapper")
                else [0.84, 0.82, 0.74]
                if name.startswith("crapper")
                else [0.44, 0.52, 0.54]
                if b
                else [0.25, 0.27, 0.3]
            )
            m.geom_rgba[k, :3] = color
    # Calibration in HUMANO/src/humano/engines/mujoco.py:_head_camera_mujoco_pose.
    from transforms3d.quaternions import quat2mat

    offset = np.array([0.05366004 + 0.0039635, 0.01752999, 0.4738702 - 0.044], dtype=np.float32)
    orient = quat2mat(np.array([0.91496, 0.0, 0.40355, 0.0], np.float32))
    torso = m.body("torso_link").id
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x360",
        "-r",
        "50",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    opt = mj.MjvOption()
    if m.nq in [51, 50] or m.nq >= 80 or m.nq == 62:
        opt.geomgroup[3] = 0
    if m.nq == 51:
        opt.geomgroup[3] = 1
    with (
        mj.Renderer(m, height=360, width=640, max_geom=max(m.ngeom + 300, 1000)) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe,
    ):
        spread = []
        motion = []
        last = None
        try:
            for q in states:
                d.qpos[:] = q
                # Update geometry without stepping dynamics or modifying the archived scene.
                mj.mj_forward(m, d)
                renderer.update_scene(d, scene_option=opt)
                a = d.xmat[torso].reshape(3, 3)
                for cam in renderer.scene.camera:
                    cam.pos[:] = d.xpos[torso] + a @ offset
                    cam.forward[:] = a @ orient[:, 0]
                    cam.up[:] = a @ orient[:, 2]
                rgb = renderer.render()
                thumb = rgb[::12, ::12].astype(float)
                spread.append(thumb.std())
                if last is not None:
                    motion.append(abs(thumb - last).mean())
                last = thumb
                require(rgb.shape == (360, 640, 3) and spread[-1] > 1, "Empty image")
                pipe.stdin.write(rgb.tobytes())
        finally:
            pipe.stdin.close()
        require(pipe.wait() == 0 and max(motion) > 0.05, "video encoding/static")
    stats = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-loglevel",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,width,height,avg_frame_rate,duration,codec_name",
                "-of",
                "json",
                str(out),
            ]
        )
    )["streams"][0]
    require(
        int(stats["nb_read_frames"]) == len(states)
        and stats["avg_frame_rate"] == "50/1"
        and (stats["width"], stats["height"]) == (640, 360),
        "Video mismatch",
    )
    return dict(
        **stats,
        path=str(out),
        bytes=out.stat().st_size,
        sha256=sha(out),
        start=start,
        end=now(),
        render_s=time.monotonic() - t,
        min_std=min(spread),
        peak_change=max(motion),
    )


def render_case(path):
    from sonic_transfer.common import read, save
    import shutil

    if (path / "video.json").exists():
        require(read(path / "video.json")["sha256"] == sha(path / "ego.mp4"), "movie changed")
        return
    root = path.parents[2]
    name = path.parent.name
    with np.load(path / "frames.npz") as z:
        info = video(path.parent, z["qpos"][:-1], path / "ego.mp4")
    label = {
        "can": "抓罐",
        "walk": "接近目标",
        "lid": "开盖",
        "cycle": "关盖再开",
        "body": "全身跟踪",
        "faucet": "开水龙头",
        "trash_can": "开桶盖",
        "oven": "开烤箱",
        "door": "关门",
        "office_chair": "推椅子",
    }[read(path.parent / "profile.json")["task"]]
    dst = root / ("_".join(root.name.split("_")[:2]) + f"_{label}{name}第一视角.mp4")
    shutil.copyfile(path / "ego.mp4", dst)
    require(sha(dst) == info["sha256"], "movie copy")
    info["shallow"] = str(dst)
    save(path / "video.json", info)
    print(root.name, name, info["render_s"], flush=True)


if __name__ == "__main__":
    import sys

    for folder in map(Path, sys.argv[1:]):
        for done in sorted(folder.glob("cases/*/done.json")):
            from sonic_transfer.common import read

            name = read(done)["selected"]
            if name:
                render_case(done.parent / name)
