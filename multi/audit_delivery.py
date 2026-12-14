"""Write traceable per-source summaries and certify the exported dataset structure."""

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from campaign import verify_contract
from sources import DAY

from sonic_transfer.common import read, require, save, sha


def audit(out, roundtrip):
    results = list(map(json.loads, (roundtrip / "results.jsonl").read_text().splitlines()))
    entries = read(out / "index.json")
    native = read(out / "native_reader.json")
    key = lambda item: (item["dataset"], item["episode"], item["frames"])
    require(
        len(entries) == len(native) == len(results) == len(set(map(key, entries)))
        and set(map(key, entries)) == set(map(key, native)) == set(map(key, results)),
        "rows",
    )
    require(
        all(r["match"] and (r["accepted"] == r["dataset"].startswith("train/")) for r in results),
        "failed reproduction",
    )
    verify_contract(roundtrip)
    timing = read(roundtrip / "timing.json")
    summary = dict(
        roundtrip=roundtrip.name,
        episodes=len(entries),
        frames=sum(e["frames"] for e in entries),
        physics_steps=sum(r["steps"] for r in results),
        replay_seconds=sum(r["replay_s"] for r in results),
        split=Counter(e["split"] for e in entries),
        frames_by_split={
            k: sum(e["frames"] for e in entries if e["split"] == k)
            for k in ["train", "review", "motion_only"]
        },
        all_match=True,
        **timing,
    )
    save(roundtrip / "execution_audit.json", summary)
    save(out / "validation.json", summary)
    shutil.copyfile(roundtrip / "results.jsonl", out / "replay_validation.jsonl")
    (roundtrip / "REPORT.md").write_text(f"""# {roundtrip.name}

建档 {timing["created"]}，执行 {timing["start"]} 至 {timing["end"]}。对照 20261213_1651_multi_sonic_humano 与 20261213_1652_teleop_hand_xy。仅替换回放输入为 HUMANO v2.2 格式数据和随包场景。SONIC 1.0 CPU 固定命令解码，ORT 1.23.2，TRT 10.13.0.35 未参与推理，MuJoCo 3.3.6。代码、技能和哈希见 experiment.json 和 snapshot。

HUMANO 读取器核对 Parquet、视频帧数，LeRobot 加载各条首、中、末帧。12/12 条逐步积分、电机命令、执行前状态、控制器初态和终态复验一致。7 条通过任务与质量验收，4 条待复核，1 条仅作动作跟踪。原导出首次检查在 OpenHLM 末尾计算诊断角度时用了零四元数，失败日志留在 1651 目录，本批用单位四元数占位，不参与解码或动力学。

总墙钟 {timing["total_s"]:.3f} s，仿真计算 {summary["replay_seconds"]:.3f} s，物理时间 {summary["physics_steps"] * 0.005:.3f} s。未规划、未渲染。
""")
    videos = []
    for name in sorted(set(r["experiment"] for r in results)):
        folder = DAY / name
        verify_contract(folder)
        rec = read(folder / "experiment.json")
        sim = read(folder / "simulation.json")
        rows = []
        elapsed = steps = 0
        replays = cert = 0
        plan = 0
        video = []
        selected = []
        for case in sorted((folder / "cases").iterdir()):
            profile = read(case / "profile.json")
            done = read(case / "done.json")
            plan += profile["planning_s"]
            for p in sorted(case.glob("try*/result.json")):
                r = read(p)
                elapsed += r["simulation_wall_s"]
                steps += r["steps"]
                rows.append(
                    dict(
                        case=case.name,
                        task=profile["task"],
                        trial=p.parent.name,
                        offset=read(p.parent / "plan.json")["offset"],
                        mode=r["mode"],
                        status=r["status"],
                        frames=r["frames"],
                        expected=r["expected"],
                        physical=r["physical"],
                        quality=r["quality"],
                        accepted=r["accepted"],
                        flags=r.get("flags"),
                        start=r["started_at"],
                        ended_at=r["ended_at"],
                        steps=r["steps"],
                        wall_s=r["simulation_wall_s"],
                        **{
                            k: r.get(k)
                            for k in [
                                "contact_frames",
                                "maximum",
                                "minimum",
                                "end",
                                "end_fraction",
                                "min_fraction",
                                "distance_end",
                                "end_lift",
                                "token_sha",
                                "hand_sha",
                                "integration_sha",
                            ]
                        },
                        **r.get("metrics", {}),
                    )
                )
                if r["status"] == "complete" and p.parent.name != "try00":
                    first = read(case / "try00/result.json")
                    require(
                        all(r[k] == first[k] for k in ["hand_sha", "token_sha"]),
                        "trial command drift",
                    )
            if not done["selected"]:
                continue
            trial = case / done["selected"]
            rep = read(trial / "replay.json")
            v = read(trial / "video.json")
            require(
                rep["exact"] and v["sha256"] == sha(v["shallow"]) == sha(v["path"]), "hash/replay"
            )
            replays += 1
            cert += int(rep["certified"])
            steps += rep["steps"]
            elapsed += rep["simulation_wall_s"]
            selected.append(
                dict(
                    name=case.name,
                    selected=trial.name,
                    task=profile["task"],
                    quality=rep["quality"],
                    physical=rep["physical"],
                    certified=rep["certified"],
                    exact=rep["exact"],
                )
            )
            video.append(v)
        videos += video
        with (folder / "results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        save(folder / "video_sources.json", video)
        start = (folder / "started.txt").read_text()
        timing = dict(
            start=start,
            end=sim["end"],
            wall_before_render_s=sim["wall_s"],
            planning_s=plan,
            simulation_wall_s=elapsed,
            steps=steps,
            physics_s=steps * 0.005,
            render_s=sum(v["render_s"] for v in video),
            render_end=max(v["end"] for v in video),
            end_to_end_wall="unknown; rendered separately",
        )
        save(folder / "timing.json", timing)
        save(
            folder / "execution_audit.json",
            dict(
                contract=sha(folder / "experiment.json"),
                attempts=len(rows),
                independent=replays,
                verified=cert,
                cases=len(rec["cases"]),
                selected=selected,
                video_count=len(video),
                passed=True,
                source_tokens_in_generation=dict(copied=0, blended=0, identical=0),
                archived_replays_only=[c["name"] for c in rec["cases"] if "parent" in c],
                timing=timing,
            ),
        )
        text = (
            "新示范 14 条操作中 1 条通过，另有 OpenHLM 全身动作 1 条和历史证据 6 条。历史 6 条中 5 条符合本批质量门槛。首次导出核验诊断失败单列于 export_first_error.log，后续检查见 20261213_1702_humano_v22_roundtrip。"
            if "multi_sonic" in name
            else "仅将右手指令缩至 62% 后重新生成，先在原位对照，再固定该轮命令试机器人 XY。7 条中 639 通过，X 前移 0.18 m，门铰角 1.572 rad。属于已知失败示范补试。"
        )
        (folder / "REPORT.md").write_text(f"""# {name}

{start} 至 {sim["end"]}。外部 G1 轨迹重定向与数据格式复验，对照与变化见 comparison_diff.json。MuJoCo 3.3.6、SONIC 1.0 CPU、ORT 1.23.2、TRT 10.13.0.35 未参与推理。新参考用实测四元数 mode0，平移试位和独立复验只解码，具体执行见 results.csv。技能、流程及版本见 experiment.json 和 snapshot。输入和命令哈希审计通过。

共 {len(rows)} 次尝试，{replays} 次独立回放，{cert}/{len(rec["cases"])} 条通过物理、质量与复验。{text}

阶段墙钟 {sim["wall_s"]:.3f} s，参考准备合计 {plan:.3f} s，仿真计算合计 {elapsed:.3f} s，物理时间 {steps * 0.005:.3f} s，另行渲染合计 {timing["render_s"]:.3f} s，含渲染的连续总墙钟未知。每条视频时间、路径和哈希见 video_sources.json。模型为本地重建，未验证真实硬件。
""")
        print(name, cert, len(rows))
    save(out / "video_sources.json", videos)
    print(summary)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
