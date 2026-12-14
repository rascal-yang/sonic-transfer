"""Compare actual execution with frozen reference fingerprints, including failed trials."""

from .common import now, read, require, save, sha
from .evidence import load_accepted
from .pipeline import index_candidate
from .records import FIXTURE, verify_contract


def differences(case):
    baseline = read(FIXTURE)["cases"][case.name]
    expected = baseline["attempts"]
    actual = {p.parent.name for p in case.glob("s*/result.json")}
    diff = {name: ["missing or extra attempt"] for name in actual.symmetric_difference(expected)}
    for name in sorted(actual.intersection(expected)):
        result = read(case / name / "result.json")
        result["body_sha"] = read(case / name / "plan.json")["body_sha"]
        keys = [k for k, v in expected[name].items() if result.get(k) != v]
        if keys:
            diff[name] = keys
    if read(case / "done.json")["selected"] != baseline["selected"]:
        diff["selection"] = ["selected"]
    return diff


def audit(folder):
    verify_contract(folder)
    record = read(folder / "experiment.json")
    rows = []
    issues = {}
    timings = read(folder / "timing.json")
    for s in record["cases"]:
        case = folder / "cases" / str(s["ep"])
        if s["regression"]:
            issues[case.name] = differences(case)
        row = index_candidate(case)
        if row:
            rows.append(row)
    save(folder / "certified.json", dict(episode_candidates=rows))
    for row in rows:
        load_accepted(folder, row["episode"])
    results = [
        read(p)
        for p in sorted(folder.glob("cases/*/*/*.json"))
        if p.name in ("replay.json", "result.json")
    ]
    for p in folder.glob("cases/*/*/result.json"):
        a = read(p)
        plan = read(p.parent / "plan.json")
        if plan["stage"] == "G":
            ref = read(p.parent.parent / plan["parent"] / "result.json")
            require(a["mode"] == "fresh tape decoder", "G interface")
            if a["status"] == "complete":
                require(all(a[k] == ref[k] for k in ["token_sha", "hand_sha"]), "Tape drift")
        else:
            require(a["mode"] == "actual quaternion mode0", "Expected live encoder")
    ok = not any(issues.values())
    checks = dict(
        checked_at=now(),
        contract=sha(folder / "experiment.json"),
        differences=issues,
        passed=ok,
        certified=len(rows),
        episodes=len(record["cases"]),
        sim_s=sum(a["sim_s"] for a in results),
        simulation_wall_s=sum(a["simulation_wall_s"] for a in results),
        steps=sum(a["steps"] for a in results),
        source_planning_s=sum(s["source_plan_s"] for s in record["cases"]),
        online_planning_s="unknown",
        rendering_s="not run",
        source_token_frames=dict(copied=0, blended=0, identical=0),
    )
    save(folder / "execution_audit.json", checks)
    count = sum(1 for p in folder.glob("cases/*/s*/result.json"))
    text = f"""# {folder.name}

{timings["started_at"]} 至 {timings["ended_at"]}，总墙钟 {timings["wall_s"]:.3f} s。目的是检查 SIMPLE MP 轨迹重定向代码重构后能否复现 {read(FIXTURE)["baseline"]}。按已选参数从原始数据重新校准，省略早期调参搜索。

MuJoCo 3.3.6，SONIC 1.0 CPU，ORT 1.23.2，TensorRT 10.13.0.35 未用于推理。校准和左肩调整使用实测姿态 mode0，G 和复验固定本轮 token 与手令。代码和技能哈希见 experiment.json 和 hashes.json。

审计结果为 {ok}，有历史对照的示范数为 {len(issues)}，差异见 execution_audit.json。独立认证 {len(rows)}/{len(record["cases"])} 条示范，共 {count} 次正式试位，校准与复验另计。初始 XY 有调整。结论仅适用于本仿真配置。

源参考准备 {checks["source_planning_s"]:.3f} s，在线规划用时未知，仿真计算合计 {checks["simulation_wall_s"]:.3f} s，仿真时间 {checks["sim_s"]:.3f} s，未渲染。各阶段实际执行结果见 cases 下的 result.json 和 replay.json。
"""
    (folder / "REPORT.md").write_text(text)
    require(ok, "Regression differences: see execution_audit.json")
