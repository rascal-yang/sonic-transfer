"""Compare synchronized original HIW MCAP RGB and certified HUMANO states. No simulation."""

from pathlib import Path
import sys, time, json, subprocess, shutil, io

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from PIL import Image, ImageDraw, ImageFont
from sonic_transfer.common import now, sha, read, save, require, digest
from sonic_transfer.source import model
import numpy as np
import mujoco as mj

sys.path.append(str(here / "assets/mcaplib"))
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

path = Path(sys.argv[1]).resolve()
case = path.parent
root = case.parents[1]
started = now()
t = time.monotonic()
row = read(case / "profile.json")
raw = read(path / "result.json")
require(
    row["lane"] == "hiw_stereo" and raw["accepted"] and read(path / "replay.json")["certified"],
    "uncertified",
)
for k, v in read(root / "contract.sha256").items():
    require(sha(root / k) == v, "contract")
source = Path(row["raw"])
for f in [source, source.parent / "channels.json", case / "scene.xml", case / "profile.json"]:
    require(sha(f) == read(root / "hashes.json")[str(f)], "input drift")
x = np.load(path / "frames.npz")["qpos"]
require(digest(x) == raw["trace_sha"], "state hash")
ts0 = read(source.parent / "channels.json")["state"][0][0]
topics = ["/camera/head/image/compressed", "/camera/left_wrist/image/compressed"]
feeds = {topic: [] for topic in topics}
with source.open("rb") as f:
    rdr = make_reader(f, decoder_factories=[DecoderFactory()], validate_crcs=True)
    for _, channel, msg, d in rdr.iter_decoded_messages(topics=topics):
        feeds[channel.topic].append([(msg.log_time - ts0) * 1e-9, bytes(d.data)])
times = [np.array([r[0] for r in feeds[k]]) for k in topics]
require(all(len(v) > 530 and np.all(np.diff(v) > 0) for v in times), "RGB timestamps")
m = model(case)
d = mj.MjData(m)
W, H = 840, 840
m.vis.global_.offwidth = W
m.vis.global_.offheight = H
m.vis.global_.fovy = 40
m.vis.quality.offsamples = 4
m.vis.headlight.ambient[:] = 0.5
m.vis.headlight.diffuse[:] = 0.54
for g, b in enumerate(m.geom_bodyid):
    color = {
        "world": [0.3, 0.34, 0.4],
        "payload": [1, 0.5, 0.1],
        "table": [0.33, 0.48, 0.51],
        "bin": [0.14, 0.19, 0.23],
    }.get(m.body(b).name)
    if color:
        m.geom_rgba[g, :3] = color
cam = mj.MjvCamera()
cam.lookat[:] = [0.06, 0.24, 0.58]
cam.distance = 2.84
cam.elevation = -23
cam.azimuth = -127
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.sitegroup[:] = 0
font = lambda n: ImageFont.truetype(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", n, index=2
)
big, small = font(25), font(19)


def render(q):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb = renderer.render()
    require(rgb.std() > 3, "empty")
    return rgb


def frame(i):
    st = np.clip(i - 65, 0, len(x) - 102) / 50
    img = Image.new("RGB", (1400, 960), "#111e2b")
    img.paste(Image.fromarray(render(x[i])), (560, 60))
    draw = ImageDraw.Draw(img)
    for j, k in enumerate(topics):
        n = int(np.argmin(abs(times[j] - st)))
        buf = feeds[k][n][1]
        with Image.open(io.BytesIO(buf)) as rgb:
            require(rgb.size == [(1280, 480), (640, 480)][j], "layout")
            img.paste(
                rgb.crop((0, 0, 640, 480)).resize((560, 420), Image.Resampling.LANCZOS),
                (0, 60 + 420 * j),
            )
        y = 72 + 420 * j
        draw.rounded_rectangle((10, y, 104, y + 34), 6, fill="#142536")
        draw.text((19, y + 1), ["头部相机", "左腕相机"][j], font=small, fill="white")
    draw.line((0, 480, 560, 480), fill="#111e2b", width=3)
    draw.line((560, 60, 560, 900), fill="#111e2b", width=4)
    draw.text((18, 9), "BitRobot HIW-500   ·   Dex1   ·   CC BY 4.0", font=big, fill="#bbe0ff")
    draw.text(
        (582, 9),
        "HUMANO   /   SONIC 1.0    ·    Dex3    ·    近似场景回放",
        font=big,
        fill="#88e4c9",
    )
    text = (
        "准备段，左侧定格"
        if i < 65
        else "保持段，左侧定格"
        if i >= len(x) - 36
        else "按传感器时间对齐"
    )
    draw.text((18, 914), f"{i / 50:05.2f} s    {text}", font=small, fill="white")
    draw.text((473, 914), "橙色为仿真瓶子    /    审核样本，未加入训练", font=small, fill="#a4c1d5")
    draw.text((1005, 914), root.name, font=small, fill="#c8d6e0")
    return img


with mj.Renderer(m, H, W) as renderer:
    render(x[0])
    render(x[0])
    if len(sys.argv) > 2:
        for i in (205, 405, 714, 750):
            frame(i).resize((700, 480)).save(f"/tmp/preview_hiw_{i}.png")
        sys.exit()
    folder = root / "comparison" / case.name
    folder.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(__file__, folder / "render.py")
    out = folder / "side_by_side.mp4"
    dest = root / (root.name[:13] + "_真机与SONIC抓瓶入桶对比.mp4")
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
            "1400x960",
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
    source=sha(source),
    trace=raw["trace_sha"],
    source_frames=[len(t) for t in times],
    timing="pre-control frames; source clamped during prefix and tail",
    left="BitRobot HIW-500 MCAP, head left stereo and left wrist RGB, nearest log time to 50Hz state resample, CC BY 4.0",
    right=str(path),
)
save(folder / "evidence.json", info)
save(root / "comparison_video_sources.json", [info])
print(info)
