"""Render source RGB and two passive HumanoidDojo views of a certified HUMANO episode."""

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
    r["task"] == "warehouse"
    and not a["warehouse"]["warnings"]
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
from dojo_rgb import fetch
from warehouse import JOINT, HANDLE, HINGE_Y, bounds

src = fetch(case)
meta = read(src.with_suffix(".json"))
require(
    sha(src) == meta["sha256"]
    and r["revision"] in meta["url"]
    and r["raw_sha"] == meta["source_sha"]
    and int(meta["nb_read_frames"]) == n - 65 - r["tail"]
    and meta["avg_frame_rate"] == "50/1",
    "source",
)
m = model(case)
d = mj.MjData(m)
m.vis.global_.offwidth = 960
m.vis.global_.offheight = 780
m.vis.global_.fovy = 41
m.vis.quality.offsamples = 4
m.vis.headlight.ambient[:] = 0.56
m.vis.headlight.diffuse[:] = 0.56
for i, b in enumerate(m.geom_bodyid):
    name = m.body(b).name
    if m.body_rootid[b] == m.body("pelvis").id:
        continue
    if i == m.geom("floor").id:
        m.geom_rgba[i, :3] = [0.25, 0.30, 0.37]
    elif name == "Warehouse_partitions":
        if m.geom(i).name not in ("factory_c283", "factory_c284", "factory_c285"):
            m.geom_group[i] = 5
        else:
            m.geom_rgba[i] = [0.48, 0.64, 0.69, 0.19]
    elif name == "F07":
        m.geom_rgba[i] = [0.26, 0.37, 0.47, 0.6]
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.geomgroup[5] = 0
opt.sitegroup[:] = 0
angle = x[:, m.joint(JOINT).qposadr[0]]
plane = bounds(m, x)[:, 2] - HINGE_Y
w = a["warehouse"]
require(
    abs(angle[-1] - w["angle_end"]) < 1e-9 and abs(min(plane[-50:]) - w["tail_plane_min_m"]) < 1e-9,
    "door",
)
m.vis.map.znear = 0.015 / m.stat.extent
m.vis.map.zfar = 12 / m.stat.extent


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


def frame(i, real):
    d.qpos[:] = x[i]
    mj.mj_forward(m, d)
    img = Image.new("RGB", (1600, 900), "#101e2a")
    img.paste(real.resize((640, 480), Image.Resampling.LANCZOS), (0, 60))
    img.paste(camera(wide, [10.74, 5.70, 0.94], 132, -21, 3.42), (640, 60))
    detail = i < w["opened"] + 15
    below = (
        camera(zoom, d.geom(HANDLE).xpos, 121, -27, 0.94)
        if detail
        else camera(zoom, [10.73, 5.73, 0.64], 90, -85, 2.79)
    )
    img.paste(below, (0, 540))
    draw = ImageDraw.Draw(img)
    draw.line((640, 60, 640, 840), width=4, fill="#0d2032")
    draw.line((0, 540, 640, 540), width=4, fill="#0d2032")
    draw.text(
        (20, 9),
        f"HumanoidDojo    /    I04   第 {r['episode']} 条原始视角",
        font=big,
        fill="#cae4f9",
    )
    draw.text(
        (666, 9),
        "HUMANO   /   SONIC 1.0     开门进入仓库    ·    局部重建   /   隔墙半透明",
        font=big,
        fill="#90eacf",
    )
    draw.rectangle((0, 540, 161, 578), fill="#101e2a")
    draw.text((14, 543), "把手接触特写" if detail else "门洞俯视", font=small, fill="#cae4f9")
    text = "准备 · 原片定格" if i < 65 else "保持 · 原片定格" if i >= n - r["tail"] else "原速同步"
    draw.text((20, 853), f"{i / 50:05.2f} s     {text}", font=small, fill="white")
    draw.text((350, 853), "HumanoidLab · Apache 2.0", font=small, fill="#a9c4d7")
    draw.text(
        (670, 853),
        f"回放门角   {np.rad2deg(angle[i]):.1f}°     /    全身越过门面   {100 * plane[i]:+.1f} cm",
        font=small,
        fill="#90eacf",
    )
    draw.text((1210, 853), root.name, font=small, fill="white")
    return img


with mj.Renderer(m, 780, 960) as wide, mj.Renderer(m, 300, 640) as zoom:
    if preview:
        for i in [155, w["peak_handle_tick"], w["opened"] - 84, w["crossed"], n - r["tail"] - 20]:
            tmp = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str((i - 65) / 50),
                    "-i",
                    str(src),
                    "-frames:v",
                    "1",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ]
            )
            frame(i, Image.frombytes("RGB", (640, 480), tmp)).resize((800, 450)).save(
                f"/tmp/warehouse_view_{i}.jpg", quality=92
            )
        sys.exit()
    folder = root / "comparison" / case.name
    dest = root / (root.name[:13] + f"_第{r['episode']}条开门进仓库原片与SONIC对比.mp4")
    index = root / "comparison_video_sources.json"
    require(not dest.exists(), "preserve originals")
    folder.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(__file__, folder / "render.py")
    out = folder / "side_by_side.mp4"
    decode = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(src),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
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
            if i == 0 or 65 < i < n - r["tail"]:
                real = Image.frombytes("RGB", (640, 480), decode.stdout.read(640 * 480 * 3))
            img = frame(i, real)
            if i % 50 == 0:
                require(np.asarray(img)[60:840, 645:, :].std() > 4, "blank")
            encode.stdin.write(img.tobytes())
        require(not decode.stdout.read(1), "source length")
    finally:
        decode.stdout.close()
        encode.stdin.close()
        a1 = decode.wait()
        a2 = encode.wait()
    require(a1 == a2 == 0, "codec error")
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
    source_url=meta["url"],
    render_script=sha(__file__),
    trace=a["trace_sha"],
    timing=f"Pre-control. 65 and {r['tail']} ticks of clamped original RGB. 50 Hz. Source eye camera, no original object pose.",
    left="HumanoidLab HumanoidDojo I04, Apache 2.0, original RGB with simulation detail below. Door frame and neighboring wall translucent in passive views.",
    right=str(path),
)
save(folder / "evidence.json", info)
import fcntl

with Path(__file__).open("rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    previous = read(index) if index.exists() else []
    for item in previous:
        require(
            item["experiment"] == root.name
            and item["right"] != str(path)
            and sha(item["path"]) == sha(item["shallow"]) == item["sha256"],
            "prior warehouse evidence",
        )
    save(index, previous + [info])
