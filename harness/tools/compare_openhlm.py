"""Render source RGB and two passive OpenHLM views of a certified HUMANO episode."""

from pathlib import Path
import sys, time, json, subprocess, shutil

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from PIL import Image, ImageDraw, ImageFont
import numpy as np

import mujoco as mj
from sonic_transfer.common import read, require, sha, now, digest, save
from sonic_transfer.source import model

path = Path(sys.argv[1]).resolve()
case = path.parent
root = case.parents[1]
preview = len(sys.argv) > 2
started = now()
tic = time.monotonic()
a = read(path / "replay.json")
r = read(case / "profile.json")
require(
    r["task"] == "redcan"
    and not a["redcan"]["warnings"]
    and r["proxy"]
    and r["lane"] == "openhlm"
    and a["certified"]
    and a["accepted"]
    and all(a["matched"].values()),
    "certificate",
)
for f, v in read(root / "contract.sha256").items():
    require(sha(root / f) == v, "contract")
for f in [case / "scene.xml", path.parent / "profile.json", Path(r["raw"])]:
    require(sha(f) == read(root / "hashes.json")[str(f)], "input")
x = np.load(path / "frames.npz")["qpos"]
n = len(x) - 1
require(digest(x) == a["trace_sha"] and n == r["ticks"], "trace")

import io
import pyarrow.parquet as pq

src = Path(r["raw"])
keys = ["head_image_left", "right_wrist_image"]
tab = pq.read_table(src, columns=keys)
require((len(tab) - 1) * 5 // 3 + 1 == n - 65 - r["tail"], "source clock")
m = model(case)
d = mj.MjData(m)
m.vis.global_.offwidth = 960
m.vis.global_.offheight = 780
m.vis.global_.fovy = 41
m.vis.quality.offsamples = 4
m.vis.headlight.ambient[:] = 0.55
m.vis.headlight.diffuse[:] = 0.55
m.geom_rgba[m.geom("floor").id, :3] = [0.25, 0.31, 0.38]
# Passive render only. The physical proxy includes just the two tops.
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.sitegroup[:] = 0
m.vis.map.znear = 0.013 / m.stat.extent
m.vis.map.zfar = 55 / m.stat.extent


def font(n):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", n, index=2)


big, small = font(26), font(19)


def camera(renderer, center, az, el, dist):
    cam = mj.MjvCamera()
    cam.lookat[:] = center
    cam.azimuth = az
    cam.elevation = el
    cam.distance = dist
    renderer.update_scene(d, camera=cam, scene_option=opt)
    return Image.fromarray(renderer.render())


def frame(i):
    d.qpos[:] = x[i]
    mj.mj_forward(m, d)
    img = Image.new("RGB", (1600, 900), "#101e2a")
    j = int(np.clip(round((i - 65) * 0.6), 0, len(tab) - 1))
    for a1, k in enumerate(keys):
        real = Image.open(io.BytesIO(tab[k][j].as_py()["bytes"])).convert("RGB")
        img.paste(real.resize((390, 390), Image.Resampling.LANCZOS), (0, 60 + 390 * a1))
    img.paste(camera(wide, [0.91, 0.02, 0.72], 117, -28, 3.10), (390, 60))
    can = d.body("payload").xpos
    img.paste(camera(zoom, can, 220, -21, 0.61), (1210, 60))
    img.paste(camera(zoom, [1.28, 0.11, 0.81], 90, -87, 1.97), (1210, 450))
    draw = ImageDraw.Draw(img)
    for j in (390, 1210):
        draw.line((j, 60, j, 840), width=4, fill="#101e2a")
    for j in [0, 1210]:
        draw.line((j, 450, j + 390, 450), width=4, fill="#101e2a")
    for X, Y, txt in [
        (0, 60, "头部"),
        (0, 450, "右腕"),
        (1210, 60, "仿真特写"),
        (1210, 450, "仿真俯视"),
    ]:
        draw.rectangle((X, Y, X + 106, Y + 33), fill="#101e2a")
        draw.text((X + 10, Y), " " + txt, font=small, fill="#cae4f9")
    draw.text((18, 9), f"OpenHLM    /    真机  #{r['episode']}", font=big, fill="#cae4f9")
    draw.text(
        (406, 9), "HUMANO     /     SONIC 1.0      红罐移到橙色垫上并返回", font=big, fill="#90eacf"
    )
    draw.text((1226, 9), "近似场景     ·     仅复核", font=big, fill="#ffc086")
    phase = "准备 · 原片定格" if i < 65 else "收尾 · 原片定格" if i >= n - r["tail"] else "原速同步"
    draw.text((18, 853), f"{i / 50:05.2f} s     {phase}", font=small, fill="white")
    draw.text(
        (407, 853),
        f"{root.name}    /    {'SONIC V2 返程规划' if i >= r['mobile']['start'] else '示范姿态重定向'}",
        font=small,
        fill="#90eacf",
    )
    tilt = np.degrees(np.arccos(np.clip(d.body("payload").xmat[8], -1, 1)))
    draw.text((1226, 853), f"罐身倾角  {tilt:04.1f}°    /    帧  {i:04d}", font=small, fill="white")
    return img


with mj.Renderer(m, 780, 820) as wide, mj.Renderer(m, 390, 390) as zoom:
    if preview:
        for i in [50, 670, 910, 1180, 1480, 1660]:
            frame(i).resize((800, 450)).save(f"/tmp/hlm_view_{i}.jpg", quality=92)
        sys.exit()
    folder = root / "comparison" / case.name
    dest = root / (root.name[:13] + "_红罐搬放真机与SONIC对比.mp4")
    require(
        not dest.exists() and not (root / "comparison_video_sources.json").exists(),
        "preserve originals",
    )
    folder.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(__file__, folder / "render.py")
    out = folder / "side_by_side.mp4"
    encode = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            "50",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i in range(n):
            img = frame(i)
            if i % 50 == 0:
                require(
                    all(
                        np.asarray(img)[y : y + 345, x0 : x0 + 300].std() > 4
                        for x0, y in [(16, 90), (16, 480), (590, 220), (1250, 90), (1250, 480)]
                    ),
                    "blank",
                )
            encode.stdin.write(img.tobytes())
    finally:
        encode.stdin.close()
        require(encode.wait() == 0, "codec error")
probe = json.loads(
    subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames,duration,avg_frame_rate",
            "-of",
            "json",
            str(out),
        ]
    )
)["streams"][0]
require(
    int(probe["nb_read_frames"]) == n
    and probe["avg_frame_rate"] == "50/1"
    and probe["codec_name"] == "h264",
    "stream",
)
shutil.copyfile(out, dest)
require(sha(out) == sha(dest), "shallow copy")
info = dict(
    **probe,
    experiment=root.name,
    start=started,
    end=now(),
    render_and_verify_s=time.monotonic() - tic,
    physics_steps=0,
    bytes=out.stat().st_size,
    sha256=sha(out),
    path=str(out),
    shallow=str(dest),
    source=str(src),
    source_sha256=sha(src),
    source_url="https://huggingface.co/datasets/OpenHLM/OpenHLM-data/resolve/"
    + r["revision"]
    + "/"
    + r["source_key"],
    render_script=sha(__file__),
    trace=a["trace_sha"],
    timing=f"Pre-control. 65 and {r['tail']} ticks of clamped RGB. 30Hz RGB nearest neighbour on nominal 50Hz grid. No source object truth.",
    left="OpenHLM HLM-12 full teleop head and right wrist. No depth calibration. Review only.",
    right=str(path),
)
save(folder / "evidence.json", info)
save(root / "comparison_video_sources.json", [info])
