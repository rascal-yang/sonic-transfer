"""Render SIMPLE-MP poses and certified MuJoCo states, without physics integration."""

from pathlib import Path
import sys, time, shutil, json, subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageFont
from sonic_transfer.common import BODY, HAND, indices
from sonic_transfer.common import now, sha, read, save, require, digest
from sonic_transfer.source import model
import numpy as np
import mujoco as mj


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
for f in [case / "scene.xml", case / "profile.json", case / "reference.npz"]:
    require(sha(f) == read(root / "hashes.json")[str(f)], "source drift")
z = np.load(case / "reference.npz")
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
    if m.body(b).name == "target":
        m.geom_rgba[g] = [0.98, 0.45, 0.09, 1]
    if m.body(b).name == "table":
        m.geom_rgba[g] = [0.39, 0.49, 0.52, 1]
    if m.body(b).name == "world":
        m.geom_rgba[g] = [0.29, 0.33, 0.42, 1]
cam = mj.MjvCamera()
cam.lookat[:] = [-0.87, 0.02, 0.99]
cam.elevation = -20
cam.azimuth = 127
cam.distance = 1.67
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.sitegroup[:] = 0
ref = np.tile(x[0], (len(z["pose"]), 1))
ref[:, :7] = z["pose"][:, :7]
ref[:, indices(m, BODY)] = z["pose"][:, 7:]
ref[:, indices(m, HAND)] = z["measured"]
ref[:, 52::7] = -10  # MP has no synchronized can pose.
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
        (0, "SIMPLE-MP    /    原示范关节    ·    50 Hz", "#b5d7ea"),
        (W, "SONIC 1.0    /    HUMANO 物理回放    ·    50 Hz", "#7ae3bc"),
    ]:
        draw.text((pos + 24, 12), txt, font=big, fill=color)
        draw.text(
            (pos + 24, H + 75),
            (
                f"第 {row['episode']} 条    /    仅显示机器人与桌面"
                if pos == 0
                else "罐子抬升   %+.1f cm" % ((x[i, 52] - x[0, 52]) * 100)
            ),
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
        f"左侧根部位置由足底估计，物体位姿缺失     /     右侧独立复验通过，罐子起点相对固定试位移动  X {delta[0] * 100:+.1f} cm   Y {delta[1] * 100:+.1f} cm",
        font=small,
        fill="#b5c5d1",
    )
    return img


with mj.Renderer(m, H, W) as renderer:
    render(x[0])
    render(x[0])
    if len(sys.argv) > 2:
        frame(177).resize((1008, 599)).save("/tmp/preview_can_zt.png")
        sys.exit()
    suffix = f"抓罐{row['episode']}"
    index = root / f"comparison_video_sources_{case.name}.json"
    require(not index.exists(), "comparison already indexed")
    folder = root / "comparison" / case.name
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
    source=sha(case / "reference.npz"),
    trace=raw["trace_sha"],
    source_frames=len(ref),
    timing="pre-control frames; source clamped during prefix and tail",
    left="source joint measurements with foot-estimated root, no target state available",
    right=str(path),
)
save(folder / "evidence.json", info)
save(index, [info])
print(info)
