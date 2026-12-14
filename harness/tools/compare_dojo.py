"""Render source RGB and two passive Dojo views of a certified HUMANO episode."""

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
    r["task"] in ("washer", "marker", "carton", "basket")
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
src = here / "assets/dojo_rgb" / r["revision"] / r["code"] / f"episode_{r['episode']:06}.mp4"
meta = read(src.with_suffix(".json"))
require(
    sha(src) == meta["sha256"]
    and r["revision"] in meta["url"]
    and r["raw_sha"] == meta["source_sha"]
    and int(meta["nb_read_frames"]) == n - 100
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
    if b == 0:
        m.geom_rgba[i, :3] = [0.28, 0.31, 0.36]
    if name == "R08":
        m.geom_rgba[i, :3] = [0.08, 0.52, 0.69]
    if name == "R08_folding_handle":
        m.geom_rgba[i, :3] = [1.0, 0.47, 0.09]
    if name == "R02":
        m.geom_rgba[i, :3] = [0.59, 0.51, 0.44]
    if name == "O11":
        m.geom_rgba[i, :3] = [1, 0.39, 0.06] if m.geom_size[i, 0] > 0.05 else [0.1, 0.13, 0.2]
    if name == "O01":
        m.geom_rgba[i, :3] = [0.63, 0.52, 0.43]
    if name == "washer_door_0":
        m.geom_rgba[i, :3] = [0.24, 0.62, 0.91]
    if name == "washer":
        m.geom_rgba[i, :3] = [0.81, 0.85, 0.87]
opt = mj.MjvOption()
opt.geomgroup[3] = 0
opt.sitegroup[:] = 0
basket = r["task"] == "basket"
carton = r["task"] == "carton"
marker = r["task"] == "marker"
if marker:
    from scipy.ndimage import gaussian_filter1d
    from sonic_transfer.common import rot

    j = m.joint("O11_free").qposadr[0]
    pos = x[:, j : j + 3]
    look = gaussian_filter1d(pos, 4, axis=0)
    R = rot(x[:, j + 3 : j + 7]).as_matrix()[:, 2, :]
    ids = np.flatnonzero(m.geom_bodyid == m.body("O11").id)
    bottom = np.min(
        [
            pos[:, 2]
            + R @ m.geom_pos[g]
            - abs(R @ rot(m.geom_quat[g]).as_matrix()) @ m.geom_size[g]
            for g in ids
        ],
        axis=0,
    )
    clear = bottom - 0.75
    require(abs(clear[-1] - a["end"]) < 1e-9, "clearance")
elif basket:
    from retail import clearance
    from sonic_transfer.common import rot
    from tools.review_basket import posture

    rejection = bool(posture(m, x)["warnings"])
    from scipy.ndimage import gaussian_filter1d

    j = m.joint("R08_free").qposadr[0]
    clear = clearance(m, x, r["deck"])
    tilt = np.degrees(np.arccos(np.clip(rot(x[:, j + 3 : j + 7]).as_matrix()[:, 2, 2], -1, 1)))
    require(
        abs(clear[-1] - a["end"]) < 1e-9
        and not a["basket"]["errors"]
        and not a["basket_fidelity"]["flags"],
        "basket verification",
    )
    look = gaussian_filter1d(
        x[:, j : j + 3] + 0.14 * rot(x[:, j + 3 : j + 7]).as_matrix()[:, :, 2], 5, axis=0
    )
elif carton:
    from scipy.ndimage import gaussian_filter1d
    from sonic_transfer.common import rot
    from carton_review import audit

    require(audit(m, x) == a["carton_review"] and not a["carton_review"]["warnings"], "tilt")
    j = m.joint("H_carton_free").qposadr[0]
    R = rot(x[:, j + 3 : j + 7]).as_matrix()
    look = gaussian_filter1d(x[:, j : j + 3] + 0.14 * R[:, :, 2], 4, axis=0)
    clear = x[:, j + 2] + 0.14 * R[:, 2, 2] - abs(R[:, 2, :]) @ np.array([0.21, 0.15, 0.14]) - 0.76
    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    require(abs(clear[-1] - a["end"]) < 1e-9, "clearance")
else:
    angle = x[:, m.joint("washer_door_0_joint").qposadr[0]]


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
    img.paste(real, (0, 60))
    if marker:
        img.paste(camera(wide, [1.99, 1.70, 0.70], -106, -20, 2.32), (640, 60))
        img.paste(camera(zoom, look[i], -55, -24, 0.42), (0, 540))
    elif basket:
        img.paste(camera(wide, [8.89, 1.91, 0.93], 65, -19, 3.05), (640, 60))
        img.paste(camera(zoom, look[i], 48, -18, 1.45), (0, 540))
    elif carton:
        img.paste(camera(wide, [6.50, 4.36, 0.78], 130, -23, 2.83), (640, 60))
        img.paste(camera(zoom, look[i], -10, -58, 1.28), (0, 540))
    else:
        img.paste(camera(wide, [3.0, 3.78, 0.68], 157, -21, 2.37), (640, 60))
        img.paste(camera(zoom, [3.0, 3.97, 0.53], 126, -26, 1.02), (0, 540))
    draw = ImageDraw.Draw(img)
    if basket and rejection:
        draw.rounded_rectangle((1215, 80, 1575, 125), radius=8, fill="#953e29")
        draw.text((1235, 84), "未入库   /   篮体倾角超限", font=big, fill="white")
    draw.line((640, 60, 640, 840), width=4, fill="#0d2032")
    draw.line((0, 540, 640, 540), width=4, fill="#0d2032")
    draw.text(
        (20, 9),
        f"Humanoid Dojo    /    {r['code']}   第 {r['episode']} 条原始视角",
        font=big,
        fill="#cae4f9",
    )
    draw.text(
        (666, 9),
        f"HUMANO   /   SONIC 1.0     {'提购物篮' if basket else '抓取马克笔' if marker else '双手抬箱' if carton else '开洗衣机门'}    ·    局部场景重建",
        font=big,
        fill="#90eacf",
    )
    draw.rectangle((0, 540, 161, 578), fill="#101e2a")
    draw.text((14, 543), "仿真接触特写", font=small, fill="#cae4f9")
    text = "准备 · 原片定格" if i < 65 else "保持 · 原片定格" if i >= n - 35 else "原速同步"
    draw.text((20, 853), f"{i / 50:05.2f} s     {text}", font=small, fill="white")
    draw.text((350, 853), "HumanoidLab  ·  Apache 2.0", font=small, fill="#a9c4d7")
    draw.text(
        (670, 853),
        f"笔底净空   {clear[i] * 100:.1f} cm    /    目标 ≥ 3 cm 持续 0.5 秒"
        if marker
        else f"篮底净空   {max(0, clear[i]) * 100:.1f} cm   /   篮体倾角   {tilt[i]:.1f}°"
        if basket
        else f"箱底净空   {max(0, clear[i] * 100):.1f} cm    /    箱体倾角   {tilt[i]:.1f}°"
        if carton
        else f"回放门角   {max(0, angle[i]):.2f} rad     /    目标 ≥ 0.65 rad 并稳定 1 秒",
        font=small,
        fill="#90eacf",
    )
    draw.text((1210, 853), root.name, font=small, fill="white")
    return img


with mj.Renderer(m, 780, 960) as wide, mj.Renderer(m, 300, 640) as zoom:
    if preview:
        for i in (
            [410, 460, 499, 550]
            if marker
            else [100, 65 + r["closure"], 65 + r["closure"] + 70, n - 45]
            if basket
            else [112, 335, 398, 494]
            if carton
            else [160, 526, 614, 679]
        ):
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
                f"/tmp/door_view_{i}.jpg", quality=92
            )
        sys.exit()
    folder = root / "comparison" / case.name
    dest = root / (
        root.name[:13]
        + (
            f"_第{r['episode']}条抓马克笔原片与SONIC对比.mp4"
            if marker
            else f"_第{r['episode']}条提篮{'倾角超限' if rejection else '原片与SONIC对比'}.mp4"
            if basket
            else "_双手抬箱原片与SONIC对比.mp4"
            if carton
            else "_开洗衣机门原片与SONIC对比.mp4"
        )
    )
    index = root / "comparison_video_sources.json"
    require(
        not dest.exists() and (marker or not index.exists()),
        "preserve originals",
    )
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
            if i == 0 or 65 < i < n - 35:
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
    timing="Pre-control. 65 and 35 ticks of clamped original RGB. 50 Hz. Source eye camera, no original object pose.",
    left=f"HumanoidLab {r['code']}, Apache-2.0, full original RGB, simulation detail below",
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
            "prior comparison evidence",
        )
    save(index, previous + [info])
