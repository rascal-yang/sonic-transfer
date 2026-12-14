"""Build the user-facing summary from the campaign's admitted integrations."""

import sys, json
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import read, save, require
from tools.efficiency_report import table
import admission
from tools.efficiency_videos import sources


def pct(a, b):
    return f"{a / b:.1%}" if b else "—"


def stages(d):
    return " / ".join(str(d[k]) for k in ("direct", "G", "local"))


def dist(rows, key):
    a = [r[key] for r in rows if r.get(key) is not None]
    return "—" if not a else f"{np.median(a):.3f}"


def bottle_report(folder, result):
    if not (folder / "grail_sensitivity.json").exists():
        return []
    data = read(folder / "grail_sensitivity.json")
    n, hits = data["sources"], data["hits"]
    require(n == result["completed"] and hits["physical"] == result["physical"]
            and hits["verified"] == result["verified"], "stale GRAIL sensitivity analysis")
    lines = [
        "## GRAIL 抓瓶",
        "",
        "用右手从桌上抓瓶并持续举稳。准备期 65 帧后才可接触，右手接触不得晚于首次抬高超过 4.5 cm。最后 1 秒的 50 帧都要抬高至少 15 cm，至少 40 帧有拇指和食指或中指在同一仿真子步各施力超过 0.1 N，末帧仍有手部接触。最后半秒上下波动小于 6 cm，机器人根部末段水平速度不超过 0.25 m/s。",
        "",
        f"物理判据还限制最后 1 秒相对示范末态的瓶轴偏差不超过 0.65 rad（约 37.2°）、瓶心高度误差不超过 15 cm。{hits['physical']}/{n} 条至少一次完成任务，{hits['basic']} 条同次通过基础动作质量。未跨过基础质量的示范中，{data['common_quality_flags'].get('grip_peak', 0)} 条所有物理成功试位都出现抓力峰值超限。",
        "",
        "下表只调整末段两项误差，保留已记录的其他预检要求。按源示范去重，同一试位须同时满足全部条件。",
        "",
        "|瓶轴误差上限|高度误差上限|通过预检|占完成示范|",
        "|---:|---:|---:|---:|",
    ]
    for deg, cm in [(15, 5), (20, 5), (15, 7.5), (20, 7.5), (25, 7.5)]:
        count = hits.get(f"{deg}deg_{cm}cm", 0)
        lines.append(f"|{deg}°|{cm} cm|{count}/{n}|{pct(count, n)}|")
    lines += [
        "",
        f"原门槛 15° 和 5 cm 下通过独立回放及文件复验 {hits['verified']} 条。其余组合是对历史试位的[离线复算](grail_sensitivity.json)，只能作为这些已记录试位可能通过后续复验的数量上限。没有用宽松条件入库。",
        "",
    ]
    return lines


def physical_report(folder, report, preview):
    sources(folder, preview)
    t = report["total"]
    lines = [
        f"# {folder.name} · SONIC 1.0 物理验收入库",
        "",
        f"{report['start']} 至 {report['end']}，共 {report['wall_s']:.1f} 秒。",
        "",
        "物理通过以任务原判据为准。入库还需真初态独立精确回放和导出文件复验。额外动作质量告警保留供分析。",
        "",
        f"共处理 {t['completed']} 条，物理通过 {t['physical']} 条。"
        + ("尚未汇总入库索引。" if preview else
           f"新增入库 {t['admitted']} 条、{t['frames']:,} 帧，每小时 {t['admitted_hour']:.2f} 条。"),
        "",
        "|来源|完成|物理通过|文件复验|入库|原位 / G / 局部入库|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for source, a in report["sources"].items():
        lines.append(f"|{source}|{a['completed']}|{a['physical']}|{a['verified']}|"
                     f"{a['admitted']}|{stages(a['admitted_increment'])}|")
    if not preview:
        table(folder / "datasets.csv", [dict(source=k, **a) for k, a in report["sources"].items()])
        save(folder / "timing.json", dict(
            start=report["start"], end=report["end"], total_s=report["wall_s"],
            planning_freeze_worker_s=t["planning_s"], simulation_worker_s=t["simulation_s"],
            ego_render_worker_s=t["rendering_s"], unmeasured="unknown",
        ))
        lines += ["", "[训练索引](physical.json) · [增量索引](new_physical.json) · "
                  "[逐条记录](trajectories.csv) · [视频记录](video_sources.json)"]
    dest = "report_preview.md" if preview else "REPORT.md"
    (folder / dest).write_text("\n".join(lines) + "\n")


def build(folder, preview=False):
    meta = read(folder / "campaign.json")
    report = read(folder / ("progress.json" if preview else "summary.json"))
    rows = read(folder / ("progress_rows.json" if preview else "trajectories.json"))
    if admission.policy(meta) == admission.PHYSICAL:
        return physical_report(folder, report, preview)
    b = report["baseline"]
    t = report["total"]
    n = t["completed"]
    strict = t["strict"]
    s = t["statuses"]
    r = report["sources"]
    videos = sources(folder, preview)
    events = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()]
    loads = [v for v in events if v["action"] == "capacity"]
    close = [v["at"] for v in events if v["action"] == "queue_closed"]
    worker = sum(x.get("elapsed_s") or 0 for x in rows)
    measured = [x["end"] for x in rows if x.get("end")]
    dispatch = sorted(x["start"] for x in rows if x.get("start"))
    proof_steps = t["independent_replay_steps"] + t["file_replay_steps"]
    timing = dict(
        start=report["start"],
        end=report["end"],
        total_s=report["wall_s"],
        worker_s=worker,
        planning_freeze_worker_s=t["planning_s"],
        simulation_worker_s=t["simulation_s"],
        simulation_and_review_worker_s=t["simulation_and_review_s"],
        ego_render_worker_s=t["rendering_s"],
        comparison_render_worker_s=sum(v["render_encoding_s"] for v in videos["comparison"]),
        first_dispatch=dispatch[0],
        last_dispatch=dispatch[-1],
        last_worker=max(measured),
        queue_closed=close[-1] if close else None,
        search_physics_steps=t["steps"],
        independent_and_parquet_steps=proof_steps,
        measured_clock="Asia/Shanghai",
        preparation_before_campaign="unknown",
        unmeasured="unknown",
    )
    if close:
        timing["index_and_coverage_wall_s"] = (
            datetime.fromisoformat(report["end"]) - datetime.fromisoformat(close[-1])
        ).total_seconds()
    selected = [r for r in rows if r["attempted"]]
    daily = []
    for d in sorted(r):
        group = [x for x in selected if x["source"] == d]
        a = r[d]
        cost = sum(x.get("elapsed_s") or 0 for x in group)
        st = a["statuses"]
        daily.append(
            dict(
                source=d,
                valid=a["valid"],
                completed=a["completed"],
                unstarted=st.get("undispatched", 0),
                direct=a["direct"],
                direct_rate=a["direct_rate"],
                physical=a["physical"],
                physical_rate=a["physical_rate"],
                g_new_physical=a["physical_increment"]["G"],
                local_new_physical=a["physical_increment"]["local"],
                strict=a["strict"],
                strict_rate=a["strict_rate"],
                strict_direct=a["strict_increment"]["direct"],
                strict_G=a["strict_increment"]["G"],
                strict_local=a["strict_increment"]["local"],
                mean_s=a["mean_s"],
                p50_s=a["p50_s"],
                p95_s=a["p95_s"],
                strict_hour=a["strict_hour"],
                frames=a["frames"],
                frames_hour=a["frames_hour"],
                worker_hours=cost / 3600,
                strict_per_worker_hour=3600 * a["strict"] / cost if cost else None,
                automated=a["automatic_rate"],
                search_budget=st.get("search_budget", 0),
                timeout=st.get("timeout", 0),
                interrupted=st.get("interrupted", 0),
                technical_error=st.get("technical_error", 0),
            )
        )
    if not preview:
        save(folder / "timing.json", timing)
        table(folder / "datasets.csv", daily)
    lines = (["**过程预览，严格入库数待全库索引复核。**", ""] if preview else []) + [
        f"# {folder.name} · 跨数据集 SONIC 1.0 转换效率",
        "",
        f"{report['start']} 至 {report['end']}，北京时间。总墙钟 {report['wall_s']:.1f} 秒，预算 10,800 秒。任务是把外部示范重定向到 HUMANO G1 Dex3，衡量每小时严格新增量。历史基线 [baseline.json](baseline.json) 有 {b['trajectories']} 条、{b['frames']:,} 帧。",
        "",
        f"**新增 {strict} 条、{t['frames']:,} 帧。按实际墙钟为 {t['strict_hour']:.2f} 条/小时、{t['frames_hour']:,.0f} 帧/小时，按完整三小时预算为 {strict / 3:.2f} 条/小时。** 合并后 [严格训练索引](strict.json) 共 {strict + b['trajectories']} 条、{t['frames'] + b['frames']:,} 帧。新增见 [增量索引](new_strict.json)。",
        "",
        f"共 {t['valid']} 条有效未测源，完成 {n} 条，{s.get('undispatched', 0)} 条未派发。物理通过 {t['physical']}/{n}（{pct(t['physical'], n)}），严格入库 {strict}/{n}（{pct(strict, n)}）。含技术异常和超时的完成记录计入分母，未派发和历史数据不计。实际搜索试位 {t['attempts']:,} 次，独立复验和导出复验另计。",
        "",
    ]
    if (folder / "stop_grail.json").exists():
        reasons = t["undispatched_reasons"]
        lines += [
            f"按用户意见，自 {read(folder / 'stop_grail.json')['time']} 停止派发 GRAIL，已开始的示范运行至结束。{reasons.get('grail_stopped', 0)} 条 GRAIL 未启动。其余来源仍用原时限，{reasons.get('dispatch_deadline', reasons.get('pending', 0))} 条未派发。详见[调度变更](dispatch_amendment.json)。",
            "",
        ]
    lines += [
        "## 各来源的新增量",
        "",
        "原位、G、局部分别表示首次原位执行、同一命令带改初始 XY、改变局部参数后重新生成及其配套 G。物理列按首次满足物理判据归因。严格列按实际入库命令归因，两者可能落在不同阶段。每列中的同一源只计一次。",
        "",
        "|来源|有效|完成|原位物理率|物理新增（原位 / G / 局部）|物理通过率|严格新增（原位 / G / 局部）|入库与比率|新增帧|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, a in [*r.items(), ("合计", t)]:
        k = a["completed"]
        lines.append(
            f"|{name}|{a['valid']}|{k}|{pct(a['direct'], k)}|{stages(a['physical_increment'])}|{pct(a['physical'], k)}|{stages(a['strict_increment'])}|{a['strict']}（{pct(a['strict'], k)}）|{a['frames']:,}|"
        )
    lanes = {}
    for item in selected:
        if item["source"] == "LocoManiLab":
            lane = item["selector"].split(":")[1].split("-")[0]
            lanes.setdefault(lane, []).append(item)
    mp = sorted((x for x in selected if x["source"] == "SIMPLE-MP"), key=lambda x: x["index"])
    lines += [
        "",
        "LocoManiLab 按示范采集控制器分组，严格入库数 / 已测数分别为 " +
        "、".join(f"{k} {sum(x['strict'] for x in v)}/{len(v)}" for k, v in sorted(lanes.items())) +
        "。转换执行端统一使用 SONIC 1.0。",
        "",
    ]
    if len(mp) >= 40:
        lines += [
            f"SIMPLE-MP 依接近历史抓取姿态的程度排序。已测的前 20 条入库 {sum(x['strict'] for x in mp[:20])} 条，最后 20 条入库 {sum(x['strict'] for x in mp[-20:])} 条。候选难度随排序变化，扩大规模时不宜直接外推早期产量。",
            "",
        ]
    lines += [
        "## 耗时与吞吐",
        "",
        "单位为秒。单条从派发至结束，共享 600 秒。搜索在剩余 60 秒时停止发起新试位。已开始的试位可完成，硬截止覆盖导出发布。吞吐按同一批次墙钟折算，可相加。每工作进程小时的产出按本来源实际占用秒数折算。自动化率为无逐条人工干预且有明确搜索或认证结论的比例。",
        "",
        "|来源|平均|P50|P95|条/小时|帧/小时|条/工作进程小时|自动化率|预留复验而停搜|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in daily:
        if not d["completed"]:
            continue
        lines.append(
            f"|{d['source']}|{d['mean_s']:.1f}|{d['p50_s']:.1f}|{d['p95_s']:.1f}|{d['strict_hour']:.2f}|{d['frames_hour']:.1f}|{d['strict_per_worker_hour']:.2f}|{d['automated']:.1%}|{d['search_budget']}|"
        )
    lines += [
        "",
        f"任务结局包括导出复验通过 {t['verified']}、候选耗尽 {s.get('exhausted', 0)}、指令未完成 {s.get('incomplete tape', 0)}、为复验停搜 {s.get('search_budget', 0)}、硬超时 {s.get('timeout', 0)}、中断 {s.get('interrupted', 0)}、技术异常 {s.get('technical_error', 0)}。整体自动化率 {t['automatic_rate']:.1%}。最后派发时间 {dispatch[-1]}，停止派发上限 {meta['stop_at']}。",
        "",
        f"运行从 6 个 worker 增到 {max(v['workers'] for v in loads)} 个。机器 CPU 占用采样均值 {np.mean([v['cpu'] for v in loads]):.1f}%，最低可用内存 {min(v['free_gib'] for v in loads):.1f} GiB。准备及冻结合计 {t['planning_s']:,.1f} 秒，搜索仿真 {t['simulation_s']:,.1f} 秒，第一视角渲染 {t['rendering_s']:,.1f} 秒。以上是各进程累计耗时，阶段可能并行。搜索 {t['steps']:,} 个物理步，独立及导出复验 {proof_steps:,} 步。未测分项为未知。详见 [计时与阶段](timing.json) 和 [事件记录](events.jsonl)。",
        "",
        "## 动作质量与判据审核",
        "",
        "按每条源是否至少出现过一次达标统计。基础质量和物理通过可能来自不同试位，同时通过后还要核对任务专用支撑、接触、姿态和严格动作门槛。腕位与手指误差为合格轨迹源时窗内左右两侧较大 P95 的跨轨迹中位数。",
        "",
        "|任务|完成|物理|基础质量|同次通过|严格|腕位 m|手指 rad|常见警告及涉及源数|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for task, a in report["tasks"].items():
        group = [v for v in selected if v["task"] == task]
        passed = [v for v in group if v["strict"]]
        freq = Counter(x[0] for v in group for x in v.get("main_warnings", []))
        notes = "，".join(f"{k} {v}" for k, v in freq.most_common(2))
        lines.append(
            f"|{task}|{len(group)}|{a['physical']}|{a['quality']}|{a['base_accepted']}|{len(passed)}|{dist(passed, 'wrist_p95_m')}|{dist(passed, 'hand_p95_rad')}|{notes}|"
        )
    lines += [
        "",
        "常见警告来自各源最常见的五项试位警告，可能并存。动作精度采用双侧腕位 P95 8 cm、峰值 16 cm，腕角 P95 25°、峰值 45°，手臂及手指 RMS 的 P95 分别为 0.20 和 0.40 rad。自由物体还检查支撑面切向滑动，瓶子末段另查高度与轴向。物理判据、力和速度限制以各冻结合同及其源码为准。",
        "",
        "抽查 20261214_1103_humano_replay_02 抱箱第 30 条原位试位，箱子已离桌，末段倾角仍达 48.5°，并有肘等额外支撑。单看抬升会误收。20261214_1103_humano_replay_04 抓笔第 44 条接触 26 帧，持续持有 0 帧。抓笔要求最后 25 帧有手指接触、无外部支撑、笔底离桌至少 3 cm，并核对末帧对指接触。固定门槛可能排除完成任务但偏离示范的其他合理动作，本批保留物理结果和严格结果两个口径。",
        "",
    ]
    lines += bottle_report(folder, r["NVIDIA-GRAIL"])
    lines += [
        "## 实测回放",
        "",
        "双视角画面由保存的实测状态渲染，颜色用于区分物体。抓笔通过和失败来自不同示范，供观察判据，无法作同源配对比较。",
        "",
    ]
    for v in sorted(videos["comparison"], key=lambda x: (not x["selected"], x["selector"])):
        lines.append(f"- [{Path(v['shallow']).stem}]({v['shallow']}) · {v['experiment_id']} · {v['selector']} · {v['trial']}")
    lines += [
        "",
        "## 接入建议",
        "",
        "1. 先扩展 SIMPLE-MP 抓罐。优先复用闭合时窗和掌腕相对物体几何，保留左手误触与右手对指检查。",
        "2. LocoManiLab 优先接入有稳定铰链参数和开合时序证据的任务。分控制器统计，单查外部碰撞和开、关两段受力。其他任务清单可检索，本批新增物理试验限于关盖再开。",
        "3. HumanoidDojo 按任务接入。保留抓笔支路，抱箱、提篮先解决倾斜及非手支撑，开门检查手柄接触期与通过门框的路径。",
        "4. GRAIL 暂停新增试验。后续先做瓶型和闭合相位的离线筛选，优先降低过大抓力与瓶轴偏差。SIMPLE-Teleop 先排查转动前的接近方向和关节偏差，再扩大固定预算。",
        "",
        "## 数据范围与复现",
        "",
        "HUMANO G1 Dex3，MuJoCo 3.3.6 以 200 Hz 积分。SONIC 1.0 CPU、ORT 1.23.2、TRT 10.13.0.35，50 Hz 控制。先按源姿态和手令做轨迹重定向，mode0 按实测根姿态编码，G 用本次生成的命令带做 decoder 精确回放。通用修复只调整手臂接近、局部跟踪误差、手指幅度和时序。传递抓罐姿态修正与腕部接触模板，未使用源全身 token 打底。每个新参考重新测量和预测。独立进程真初态复验后按文件回放。模型、代码、技能与接口哈希见各 experiment.json、hashes.json、runtime.json 和 execution_audit.json。",
        "",
        f"共生成 {t['generated']:,} 帧，源全身 token 直接复制和混合均为 0。提供源 token 的已比对试位中，逐字节相同共 {sum(x.get('byte_equal') or 0 for x in selected)} 帧。无源 token 的记录保留为空。独立回放单独计步。顺序搜索的阶段增量无法证明算法因果优势，按几何相似度选样的结果也不代表全库成功率。",
        "",
        "SIMPLE-MP 抓罐 98 条排除历史 215–218。新增 GRAIL 瓶型 301 条，3 条桌面接触不符，3 条网格不支持，20 条初态碰撞，275 条进入队列。LocoManiLab 三种控制器共 204 条，排除 3 条历史。首批按原排名处理 69 条 HumanoidDojo 和 24 条 SIMPLE-Teleop，补充来源轮转。源身份按原始文件 SHA-256 判定，无法识别所有重编码重复。",
        "",
        "近似场景沿用历史独立复验，本次重新核对文件及审计。三者训练权限均关闭，不计入新转化分母。RoboHome 仅有资产清单，未找到可配对核验的示范及物理初态。",
        "",
    ]
    for a in read(folder / "review_only.json")["verified"]:
        lines.append(
            f"- {a['source']} · {a['experiment_id']} · {a['frames']:,} 帧 · [独立回放]({a['verification']}/REPORT.md)"
        )
    if not preview and (folder / "bundle.json").exists():
        bundle = read(folder / "bundle.json")
        lines += ["", f"[HUMANO v2.2 新增数据包]({Path(bundle['file']).name}) · [校验和](SHA256SUMS) · [解包验证](delivery.json)"]
    lines += [
        "",
        "[来源明细](datasets.csv) · [全部源及逐条路径](trajectories.csv) · [逐条 JSON](trajectories.json) · [统计原始值](summary.json) · [抽样视频与哈希](video_sources.json) · [批次配置](campaign.json)",
    ]
    (folder / ("report_preview.md" if preview else "REPORT.md")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), "--preview" in sys.argv)
