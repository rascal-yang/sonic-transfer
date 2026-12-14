"""Render two passive views of a measured campaign attempt with provenance and task metrics."""

import json, sys, subprocess, time, shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco as mj
import admission
from sonic_transfer.common import now, require, save, read, sha, digest, rot
from sonic_transfer.source import model
from sources import HINGE, LID
from scipy.ndimage import gaussian_filter1d

# Wide camera, detail camera and payload joint for automatic detail tracking.
VIEWS = {
    "carton": (
        "双手抬箱",
        ([6.50, 4.36, 0.78], 130, -23, 2.83),
        (None, -10, -58, 1.30),
        "H_carton_free",
    ),
    "faucet": (
        "转水龙头",
        ([-0.91, 0, 0.83], 118, -10, 2.16),
        ([-0.744, 0, 0.86], 60, -62, 0.80),
        None,
    ),
    "can": ("抓罐", ([-0.89, 0.02, 0.88], 127, -23, 2.17), (None, 82, -22, 0.83), "target"),
    "bottle": ("抓瓶", ([-0.07, 0.39, 0.84], 54, -23, 2.42), (None, 96, -24, 0.94), "payload_free"),
    "cycle": (
        "关盖再开",
        ([0.04, 2.79, 0.78], 38, -18, 2.54),
        ([0.04, 3.09, 0.74], 36, -22, 1.18),
        None,
    ),
    "basket": ("提购物篮", ([8.89, 1.91, 0.93], 65, -19, 3.05), (None, 48, -18, 1.45), "R08_free"),
    "marker": ("抓笔", ([1.99, 1.70, 0.70], -106, -20, 2.32), (None, -55, -24, 0.42), "O11_free"),
    "warehouse": ("开门进仓库", (None, 135, -15, 3.40), (None, 58, -17, 1.65), None),
}
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
big, mid, small = [ImageFont.truetype(FONT, n, index=2) for n in (32, 23, 19)]


def render(path, preview=False, campaign=None):
    start = now()
    t = time.monotonic()
    case = path.parent
    root = case.parents[1]
    row = read(case / "profile.json")
    a = read(path / "result.json")
    plan = read(path / "plan.json")
    task = row["task"]
    selected = read(case / "done.json")["selected"] == path.name
    require(
        read(root / "execution_audit.json")["passed"]
        and all(sha(root / k) == v for k, v in read(root / "contract.sha256").items()),
        "experiment",
    )
    if selected:
        replay = read(path / "replay.json")
        require(
            replay["certified"]
            and replay["exact"]
            and replay["integration_sha"] == a["integration_sha"],
            "uncertified",
        )
        physical = admission.frozen_policy(root) == admission.PHYSICAL
        if campaign is None:
            index_name = "physical.json" if physical else "strict.json"
            index = read(Path(__file__).resolve().parents[1] / index_name)
            require(
                any(r["integration"] == a["integration_sha"] for r in index["train"]), "not indexed"
            )
        else:
            from tools.strict_index import proof

            verified = read(campaign / "incremental" / (a["integration_sha"] + ".json"))
            item = verified["row"]
            require(
                not verified["flags"]
                and item["integration"] == a["integration_sha"]
                and item["path"] == str(path)
                and proof(item) == verified["proof"],
                "independent and file verification",
            )
    trace = path / ("frames.npz" if selected else "video_sample.npz")
    states = np.load(trace)["qpos"]
    require(digest(states) == a["trace_sha"] and len(states) == a["frames"] + 1, "trace")
    hashes = read(root / "hashes.json")
    for p in (case / "scene.xml", case / "profile.json"):
        require(sha(p) == hashes[str(p)], "input")
    label, wide, detail, key = VIEWS[task]
    m = model(case)
    d = mj.MjData(m)
    W, H = 704, 616
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    m.vis.global_.fovy = 41
    m.vis.quality.offsamples = 4
    m.vis.headlight.ambient[:] = 0.54
    m.vis.headlight.diffuse[:] = 0.57
    colors = {
        "H_carton": (0.95, 0.55, 0.16),
        "target": (0.99, 0.46, 0.08),
        "payload": (0.98, 0.42, 0.09),
        "table": (0.38, 0.51, 0.54),
        "O11": (0.95, 0.39, 0.08),
        "R08": (0.08, 0.53, 0.68),
        "R08_folding_handle": (0.98, 0.46, 0.07),
        LID: (0.15, 0.55, 0.83),
    }
    for i, bid in enumerate(m.geom_bodyid):
        name = m.body(bid).name
        if not bid:
            m.geom_rgba[i, :3] = (0.25, 0.32, 0.40)
        if task == "cycle" and name.startswith("crapper_"):
            m.geom_matid[i] = -1
            m.geom_rgba[i, :3] = (0.72, 0.80, 0.85)
        if name in colors:
            m.geom_matid[i] = -1
            m.geom_rgba[i, :3] = colors[name]
        if (
            task == "cycle"
            and bid
            and not name.startswith("crapper_")
            and m.body_rootid[bid] != m.body("pelvis").id
        ):
            m.geom_group[i] = 5
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    if task == "cycle":
        opt.geomgroup[5] = 0
    opt.sitegroup[:] = 0
    if key:
        j = m.joint(key).qposadr[0]
        pos = gaussian_filter1d(states[:, j : j + 3], 5, axis=0)
        up = rot(states[:, j + 3 : j + 7]).as_matrix()[:, 2, 2]
        tilt = np.rad2deg(np.arccos(up.clip(-1, 1)))
        if task == "bottle":
            axis = rot(states[:, j + 3 : j + 7]).as_matrix()[:, :, 2]
            delta = np.rad2deg(np.arccos((axis @ row["source_end_axis"]).clip(-1, 1)))
            if "axis_error_rad" in a:
                require(abs(delta[-50:].max() - np.rad2deg(a["axis_error_rad"]["maximum"])) < 1e-6, "axis")
    else:
        pos = states[:, :3]
    n = len(states) - 1
    color = "#65e1bc" if selected else "#ffb06b"
    recipe = plan["recipe"]
    method = ("原位" if path.name == "try00" else "G 摆位") if recipe == "direct" else "局部修复"
    verdict = "严格入库" if selected else "未通过"
    if selected and physical:
        verdict = "物理验收入库"
    if selected and campaign:
        verdict = "独立回放及文件复验通过"
    if task == "marker":
        ids = np.where(m.geom_bodyid == m.body("O11").id)[0]
        if not selected and not a["held_frames"]:
            verdict = "接触后未持笔离桌" if a["contact_frames"] else "未接触"
    if task == "carton" and not selected and "carton_tilt" in a["carton_review"]["warnings"]:
        verdict = "已抬起，倾角及支撑未通过"
    filename = root.name[:13] + "_" + label + ("认证回放" if selected else "失败复盘") + ".mp4"
    out = path / "comparison" / filename
    dest = root / filename
    if not preview:
        out.parent.mkdir(exist_ok=True)
        require(not out.exists() and not dest.exists(), "existing video")
    started = time.monotonic()
    with mj.Renderer(m, height=H, width=W) as renderer:

        def frame(i):
            d.qpos[:] = states[i + 1]
            mj.mj_forward(m, d)
            img = Image.new("RGB", (2 * W, H + 184), "#101c27")
            draw = ImageDraw.Draw(img)
            for k, (look, az, el, dist) in enumerate([wide, detail]):
                cam = mj.MjvCamera()
                cam.lookat[:] = look if look is not None else pos[i + 1]
                cam.azimuth = az
                cam.elevation = el
                cam.distance = dist
                renderer.update_scene(d, camera=cam, scene_option=opt)
                rgb = renderer.render()
                require(rgb.std() > 3, "blank")
                img.paste(Image.fromarray(rgb), (k * W, 76))
            draw.rectangle((W - 2, 76, W + 2, H + 76), fill="#101c27")
            draw.text((25, 13), label + "    /    " + method, font=big, fill="#eff6ff")
            draw.text((W + 18, 13), verdict, font=big, fill=color)
            draw.text(
                (2 * W - 26, 29),
                f"{(i + 1) / 50:05.2f}  /  {n / 50:.2f} s",
                font=small,
                fill="#a7c9e2",
                anchor="ra",
            )
            draw.rectangle((0, H + 76, 2 * W * (i + 1) / n, H + 80), fill=color)
            if task == "marker":
                clear = (
                    min(
                        d.geom_xpos[g, 2] - abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                        for g in ids
                    )
                    - 0.75
                )
                if i == n - 1:
                    require(abs(clear - a["end"]) < 1e-8, "clearance")
                metric = f"笔底离桌   {max(0.0, clear) * 100:.1f} cm     /     末段要求   ≥ 3 cm，连续持有 25 帧"
            elif key:
                metric = (
                    f"物体中心高度变化    {(states[i + 1, j + 2] - states[0, j + 2]) * 100:+.1f} cm"
                )
                if task == "carton":
                    metric += f"      倾角    {tilt[i + 1]:.1f}°"
                if task == "bottle":
                    metric = f"抬升    {(states[i + 1,j+2] - row['object_start'][2])*100:+.1f} cm    /    距示范末态瓶轴    {delta[i + 1]:.1f}°"
            elif task == "faucet":
                metric = (
                    "手柄转角    %.2f rad"
                    % (states[i + 1, m.joint("articulate_joint_0").qposadr[0]])
                )
            elif task == "cycle":
                metric = "盖板开度    %.1f%%" % (
                    -states[i + 1, m.joint(HINGE).qposadr[0]] / 1.51844 * 100
                )
            else:
                metric = f"实测帧    {i + 1} / {n}"
            draw.text(
                (25, H + 94),
                f"{row['source']}     ·     {case.name}     /     {path.name}",
                font=mid,
                fill="white",
            )
            draw.text((W + 18, H + 94), metric, font=mid, fill="white")
            draw.text((25, H + 139), root.name, font=small, fill="#a7c9e2")
            draw.text(
                (W + 18, H + 139),
                "HUMANO   /   G1 Dex3     ·     SONIC 1.0 CPU     ·     50 Hz     ·     重建场景",
                font=small,
                fill="#a7c9e2",
            )
            return img

        if preview:
            frame(int(n * 0.83)).resize((880, 500)).save("/tmp/efficiency_preview.jpg")
            return
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1408x800",
                "-r",
                "50",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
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
                proc.stdin.write(frame(i).tobytes())
        finally:
            proc.stdin.close()
            rc = proc.wait()
        require(rc == 0, "ffmpeg")
    render_s = time.monotonic() - started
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
                out,
            ]
        )
    )["streams"][0]
    require(int(probe["nb_read_frames"]) == n and probe["avg_frame_rate"] == "50/1", "stream")
    shutil.copyfile(out, dest)
    require(sha(out) == sha(dest), "shallow video copy")
    evidence = dict(
        experiment_id=root.name,
        source=str(out),
        shallow=str(dest),
        sha256=sha(out),
        trace=str(trace),
        trace_sha256=sha(trace),
        script_sha256=sha(__file__),
        started_at=start,
        ended_at=now(),
        planning_s=started - t,
        render_encoding_s=render_s,
        simulation_s=0,
        physics_steps=0,
        total_s=time.monotonic() - t,
        bytes=dest.stat().st_size,
        **probe,
    )
    save(root / ("comparison_" + path.name + "_sources.json"), evidence)
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--campaign", type=Path)
    args = parser.parse_args()
    render(args.path.resolve(), args.preview, args.campaign)
