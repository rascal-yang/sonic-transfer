"""Compare source RGB with a certified 50 Hz replay. Static FK only."""

import sys, time, subprocess, shutil, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import cv2, numpy as np
from sonic_transfer.common import read, require, save, sha, now
from sonic_transfer.source import model
from tools.review_faucet import review

started = now()
t = time.monotonic()
path = Path(sys.argv[1]).resolve()
case = path.parent
root = case.parents[1]
row = read(case / "profile.json")
raw = read(path / "replay.json")
for f, h in read(root / "contract.sha256").items():
    require(sha(root / f) == h, "contract drift")
for f in [case / "scene.xml", case / "profile.json", Path(row["raw"])]:
    require(sha(f) == read(root / "hashes.json")[str(f)], "source drift")
from simple_inputs import put, HUB, REV, check as verify_episode
import urllib.request

ep = row["episode"]
verify_episode(ep)
source = Path(__file__).resolve().parents[1] / "assets/simple_rgb" / f"{ep}.mp4"
name = f"videos/chunk-000/egocentric/episode_{ep:06}.mp4"
url = HUB + name
meta = source.parent / "index539.json"
require(
    row["revision"] == REV
    and sha(meta) == "2b92c99ed84bdb1bb8b407ba42253699f4e1499e9da6add38e64ce45b733a160",
    "source manifest",
)
(oid,) = [v["lfs"]["oid"] for v in read(meta) if v["path"] == name]
if not source.exists():
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(64 << 20)
    import hashlib

    require(hashlib.sha256(data).hexdigest() == oid, "RGB integrity")
    put(source, data)
require(sha(source) == oid, "source episode")
require(sha(path / "ego.mp4") == read(path / "video.json")["sha256"], "ego")
x = np.load(path / "frames.npz")["qpos"]
m = model(case)
d = mj.MjData(m)
audit = review(path, m, x, raw)
require(not audit["warnings"] and raw["certified"], "uncertified")
cams = []
for pos, az, el, dist in [([-0.744, 0, 0.86], 60, -62, 0.77), ([-0.91, 0.0, 0.69], 118, -10, 2.18)]:
    c = mj.MjvCamera()
    c.lookat[:] = pos
    c.azimuth = az
    c.elevation = el
    c.distance = dist
    cams.append(c)
w, h = 520, 772
m.vis.global_.offwidth = w
m.vis.global_.offheight = h
m.vis.global_.fovy = 43
m.vis.headlight.ambient[:] = 0.45
for i, b in enumerate(m.geom_bodyid):
    if m.body(b).name == "link_0":
        m.geom_matid[i] = -1
        m.geom_rgba[i] = [1, 0.47, 0.05, 1]
    if m.body(b).name in ("world", "table"):
        m.geom_rgba[i] = [0.29, 0.39, 0.48, 1] if not b else [0.44, 0.53, 0.57, 1]
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.sitegroup[:] = 0
font = lambda n: ImageFont.truetype(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", n, index=2
)
big, small = font(24), font(20)


def frames(file, n):
    cap = cv2.VideoCapture(str(file))
    require(cap.get(cv2.CAP_PROP_FPS) == 50, "fps")
    vals = []
    while True:
        ok, rgb = cap.read()
        if not ok:
            break
        require(rgb.shape == (360, 640, 3) and rgb.std() > 3, "RGB")
        vals.append(Image.fromarray(rgb[:, :, ::-1]))
    cap.release()
    require(len(vals) == n, "frames")
    return vals


ref = frames(source, len(x) - 101)
ego = frames(path / "ego.mp4", len(x) - 1)


def frame(i):
    out = Image.new("RGB", (1680, 900), "#0e1a25")
    out.paste(ref[np.clip(i - 65, 0, len(ref) - 1)], (0, 52))
    out.paste(ego[i], (0, 464))
    d.qpos[:] = x[i]
    mj.mj_forward(m, d)
    for col, cam in enumerate(cams):
        renderer.update_scene(d, camera=cam, scene_option=opt)
        a = renderer.render()
        require(a.std() > 3, "empty")
        out.paste(Image.fromarray(a), (640 + w * col, 52))
    draw = ImageDraw.Draw(out)
    for x0, y, title, color in [
        (18, 8, f"SIMPLE-Teleop   /   第 {ep} 条原片", "#b8d8fd"),
        (18, 420, "SONIC 1.0   /   HUMANO 第一视角", "#82ebc6"),
        (662, 8, "把手特写    ·    橙色为活动件", "#fbb76c"),
        (1182, 8, "SONIC 1.0   /   全身回放", "#82ebc6"),
    ]:
        draw.text((x0, y), title, fill=color, font=big)
    for x0 in (640, 1160):
        draw.line((x0, 52, x0, 824), fill="#0e1a25", width=4)
    stage = "准备 · 原片定格" if i < 65 else "收尾 · 原片定格" if i >= 65 + len(ref) else "同步示范"
    angle = x[i, m.joint("articulate_joint_0").qposadr[0]]
    draw.text(
        (18, 835), f"{root.name}     /     {i / 50:.2f} s    {stage}", font=small, fill="#d4e5f4"
    )
    draw.text(
        (18, 866),
        f"50 Hz    机器人起点偏移  X {audit['reset_xy_m'][0] * 100:+.1f} cm    Y {audit['reset_xy_m'][1] * 100:+.1f} cm",
        font=small,
        fill="#bacdda",
    )
    draw.text(
        (662, 842),
        f"把手转角   {angle:+.3f} rad    /    目标绝对值 > 0.700",
        font=small,
        fill="#fbb76c",
    )
    draw.text(
        (1182, 842),
        (
            f"右腕参考    预移 +{row['balance_cm']} cm    ·    横移 −{row['sweep_cm']} cm"
            if "balance_cm" in row
            else f"右腕横移参考    {row['sweep_cm']} cm   ·   回放实测状态"
        ),
        font=small,
        fill="#82ebc6",
    )
    return out


with mj.Renderer(m, h, w) as renderer:
    frame(0)
    frame(0)
    if len(sys.argv) > 2:
        frame(min(len(x) - 2, 65 + row["closure"] + 25)).resize((1120, 600)).save(
            f"/tmp/preview{ep}.jpg", quality=94
        )
        sys.exit()
    index = root / "comparison_video_sources.json"
    suffix = f"第{ep}条转水龙头"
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
            "1680x900",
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
    source_path=str(source),
    url=url,
    ego_sha=sha(path / "ego.mp4"),
    trace=raw["trace_sha"],
    source_frames=len(ref),
    timing="pre-control frames; source clamped during prefix and tail",
    left="SIMPLE 50 Hz original simulation RGB above SONIC ego",
    right=str(path),
)
save(folder / "evidence.json", info)
save(index, [info])
print(info)
