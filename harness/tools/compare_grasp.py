"""Render measured GRAIL samples and certified MuJoCo states, without physics integration."""

from pathlib import Path
import sys, time, shutil, json, subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageFont
from contact_review import template
from sonic_transfer.common import now, sha, read, save, require, digest
from sonic_transfer.source import model
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation, Slerp

path = Path(sys.argv[1]).resolve()
case = path.parent
root = case.parents[1]
started = now()
t = time.monotonic()
row = read(case / "profile.json")
raw = read(path / "result.json")
delta = read(path / "plan.json")["offset"]
require(raw["accepted"] and read(path / "replay.json")["certified"], "uncertified")
for k, v in read(root / "contract.sha256").items():
    require(sha(root / k) == v, "contract")
for f in [case / "scene.xml", case / "profile.json", Path(row["grail_data"])]:
    require(sha(f) == read(root / "hashes.json")[str(f)], "source drift")
z = np.load(row["grail_data"])
x = np.load(path / "frames.npz")["qpos"]
require(digest(x) == raw["trace_sha"], "trace")
m = model(case)
d = mj.MjData(m)
W, H = 720, 720
m.vis.global_.offwidth = W
m.vis.global_.offheight = H
m.vis.quality.offsamples = 4
m.vis.global_.fovy = 39
m.vis.headlight.ambient[:] = 0.50
m.vis.headlight.diffuse[:] = 0.58
for g, b in enumerate(m.geom_bodyid):
    if m.body(b).name == "payload":
        m.geom_rgba[g] = [0.98, 0.45, 0.09, 1]
    if m.body(b).name == "table":
        m.geom_rgba[g] = [0.39, 0.49, 0.52, 1]
    if m.body(b).name == "world":
        m.geom_rgba[g] = [0.29, 0.33, 0.42, 1]
cam = mj.MjvCamera()
cam.lookat[:] = [-0.07, 0.39, 0.675]
cam.elevation = -14
cam.azimuth = 54
cam.distance = 2.23
wide = sys.argv[2:] == ["--wide"]
if wide:
    cam.lookat[2] = 0.865
    cam.distance = 2.82
    cam.elevation = -12
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.sitegroup[:] = 0
samples = np.stack([template(m, z, i) for i in range(len(z["obj"]))])
ref = np.empty((2 * len(samples) - 1, m.nq))
ref[::2] = samples
ref[1::2] = (samples[1:] + samples[:-1]) / 2
for sl in [slice(3, 7), slice(-4, None)]:
    ref[:, sl] = Slerp(
        np.arange(len(samples)), Rotation.from_quat(np.roll(samples[:, sl], -1, axis=1))
    )(np.arange(len(ref)) * 0.5).as_quat()[:, [3, 0, 1, 2]]
font = lambda n: ImageFont.truetype(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", n, index=2
)
big, small = font(26), font(19)


def render(q):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    renderer.update_scene(d, camera=cam, scene_option=opt)
    a = renderer.render()
    require(a.std() > 3, "blank")
    return a


def frame(i):
    src = ref[np.clip(i - 65, 0, len(ref) - 1)]
    img = Image.new("RGB", (W * 2, H + 136), "#101820")
    for col, q in enumerate([src, x[i]]):
        img.paste(Image.fromarray(render(q)), (col * W, 68))
    draw = ImageDraw.Draw(img)
    draw.line((W, 0, W, H + 68), fill="#101820", width=4)
    for pos, txt, color in [
        (0, "GRAIL    /    原示范姿态    ·    25 Hz 插值", "#b5d7ea"),
        (W, "SONIC 1.0    /    HUMANO 物理回放    ·    50 Hz", "#7ae3bc"),
    ]:
        draw.text((pos + 24, 12), txt, font=big, fill=color)
        draw.text(
            (pos + 24, H + 75),
            "瓶子抬升   %+.1f cm"
            % (((src if pos == 0 else x[i])[-5] - row["object_start"][2]) * 100),
            font=small,
            fill="white",
        )
    label = (
        "准备段  ·  左侧定格"
        if i < 65
        else "保持段  ·  左侧定格"
        if i >= 65 + len(ref)
        else "同步示范"
    )
    draw.text((340, H + 75), f"{i / 50:05.2f} s     {label}", font=small, fill="#c4d2db")
    draw.text((W + 290, H + 75), root.name, font=small, fill="#c4d2db")
    draw.text(
        (24, H + 104),
        f"{row['source_key']}    /    同一固定视角    /    右侧机器人起点 Y {row.get('start_y', 0) * 100:+.2f} cm，瓶子初始 XY 相对左侧移 {delta[0] * 100:+.1f} cm、{delta[1] * 100:+.1f} cm",
        font=small,
        fill="#b5c5d1",
    )
    return img


with mj.Renderer(m, H, W) as renderer:
    render(x[0])
    render(x[0])
    if len(sys.argv) > 2 and not wide:
        frame(332).resize((1008, 599)).save("/tmp/preview_grail_zt.png")
        sys.exit()
    suffix = {"alcohol_7__005": "抓酒瓶", "beer_6__002": "抓啤酒瓶"}.get(row["source_key"], "抓瓶")
    if row.get("rescue"):
        kind = {"alcohol": "酒瓶", "beer": "啤酒瓶", "bottled": "水瓶"}[
            row["source_key"].split("_")[0]
        ]
        suffix = f"抓{kind}第{row['episode']:03}条"
    index = root / (
        f"comparison_video_sources_{case.name}.json"
        if row.get("roll_prep")
        else "comparison_video_sources.json"
    )
    if wide:
        suffix = f"{suffix}第{row['episode']:03}条全身"
        index = root / f"comparison_video_sources_wide_{case.name}.json"
    require(not index.exists(), "comparison already indexed")
    folder = root / ("comparison_wide" if wide else "comparison") / case.name
    folder.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(__file__, folder / "render.py")
    out = folder / "side_by_side.mp4"
    dest = root / (root.name[:13] + f"_{suffix}原动作与SONIC对比.mp4")
    require(not dest.exists(), "collision")
    proc = subprocess.Popen(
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
            f"{W * 2}x{H + 136}",
            "-r",
            "50",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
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
        for i in range(len(x) - 1):
            proc.stdin.write(frame(i).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    require(rc == 0, "encode")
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
require(int(probe["nb_read_frames"]) == len(x) - 1 and probe["avg_frame_rate"] == "50/1", "frames")
shutil.copyfile(out, dest)
require(sha(out) == sha(dest), "copy")
info = dict(
    **probe,
    experiment=root.name,
    start=started,
    end=now(),
    render_and_verify_s=time.monotonic() - t,
    physics_steps=0,
    bytes=out.stat().st_size,
    sha256=sha(out),
    path=str(out),
    shallow=str(dest),
    render_script=sha(__file__),
    source=sha(row["grail_data"]),
    trace=raw["trace_sha"],
    source_frames=len(ref),
    timing="pre-control frames; source clamped during prefix and tail",
    left="source pose interpolation in HUMANO geometry",
    right=str(path),
)
save(folder / "evidence.json", info)
save(index, [info])
print(info)
