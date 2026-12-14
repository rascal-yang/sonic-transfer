"""Reconcile source-level campaign outcomes with immutable contracts and the frozen admission policy."""

import sys, json, csv, shutil, time, argparse
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import now, require, sha, read
import admission
from efficiency_queue import plans, HERE
from autoqueue import atomic

SOURCES = {
    "mp": "SIMPLE-MP",
    "grail": "NVIDIA-GRAIL",
    "loco": "LocoManiLab",
    "simple": "SIMPLE-Teleop",
    "dojo": "HumanoidDojo",
}
LABELS = {
    "R02": "提篮",
    "O03": "抓笔",
    "I04": "开门",
    "H01": "抱箱",
    "simple": "转水龙头",
    "grail": "抓瓶",
    "mp": "抓罐",
    "loco": "关盖再开",
}
FAILURES = {"technical_error", "interrupted", "timeout"}
STAGES = ("direct", "G", "local")


def table(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                    for k, v in r.items()
                }
            )


def verify_contract(folder):
    proof = read(folder / "contract.sha256")
    require(
        "experiment.json" in proof
        and "hashes.json" in proof
        and all(sha(folder / n) == v for n, v in proof.items()),
        str(folder),
    )


def runtime_summary(rows):
    expected = None
    checked = 0
    for r in rows:
        for field in ("root", "verification"):
            if not r.get(field):
                continue
            path = Path(r[field]) / "runtime.json"
            if r["status"] in FAILURES and not path.is_file():
                continue
            info = read(path)
            models = info["model_sha256"]
            providers = info["actual_session_providers"]
            require(
                info["passed"] and info["sessions_loaded"] and info["sonic_version"] == "1.0"
                and info["versions"]["tensorrt"] == "10.13.0.35"
                and info["versions"]["onnxruntime"] == "1.23.2"
                and len(models) == 3 and set(models) == set(providers)
                and all(p == ["CPUExecutionProvider"] for p in providers.values()),
                "session mismatch " + str(path),
            )
            if expected is None:
                expected = models
            require(models == expected, "model drift " + str(path))
            r[field + "_runtime_sha256"] = sha(path)
            checked += 1
    return dict(loaded_session_records=checked, model_sha256=expected)


def proxy_review():
    # Historical isolated exports only. Re-read existing file hashes and replay audits.
    records = []
    for item in read(HERE / "review_catalog.json")["new"]:
        root = Path(item["root"])
        verification = Path(item["verification"])
        verify_contract(verification)
        audit = read(verification / "execution_audit.json")
        proof = read(root / "verification.json")
        require(
            item["split"] == "review"
            and item["proxy"]
            and not (root / "train").exists()
            and read(root / "review_only.json")["training_allowed"] is False
            and item["review"]["training_allowed"] is False
            and audit["passed"]
            and Path(audit["published"]) == root
            and proof["results"] == audit["results"]
            and all(sha(root / f) == h for f, h in proof["files"].items()),
            "review split",
        )
        (v,) = [v for v in proof["results"] if v["integration"] == item["integration"]]
        require(v["accepted"] and v["match"] and v["steps"] == item["frames"] * 4, "proxy mismatch")
        records.append(
            {
                k: item[k]
                for k in (
                    "source",
                    "frames",
                    "source_id",
                    "experiment_id",
                    "verification",
                    "root",
                    "integration",
                    "sha",
                )
            }
        )
    return records


def audit_job(folder, i, job, strict, meta, final):
    key = job["row"]["raw_sha"]
    selector = job["row"]["selector"]
    code = selector.split(":")[0]
    r = dict(
        batch=folder.name,
        index=i,
        selector=selector,
        source=SOURCES[code],
        task=LABELS[job["code"].split(":")[0]],
        raw_sha=key,
        status="undispatched",
        strict=False,
        admitted=False,
        attempted=False,
    )
    path = folder / f"{i:04}"
    if not path.exists():
        if code == "grail" and (folder.parent / "stop_grail.json").is_file():
            r["not_dispatched_reason"] = "grail_stopped"
        else:
            r["not_dispatched_reason"] = "dispatch_deadline" if final else "pending"
        return r
    if not (path / "result.json").exists():
        require(not final, "unfinished at final audit")
        r["status"] = "running"
        return r
    v = read(path / "result.json")
    r.update(
        status=v["status"],
        elapsed_s=v.get("elapsed_s"),
        end=v.get("end"),
        attempted=True,
        attempts=0,
        direct=False,
        physical=False,
        quality=False,
        base_accepted=False,
        strict_stage=None,
        first_physical=None,
        frames=0,
        certified=False,
        steps=0,
        simulation_s=0.0,
        verified=v["status"] == "verified",
        failure=None,
        automatic=v["status"] not in FAILURES,
    )
    if "clock" in v:
        c = v["clock"]
        require(
            c["start"] < meta["stop_dispatch"]
            and c["deadline"] <= meta["deadline"]
            and c["deadline"] - c["start"] == 600
            and c["raw_sha"] == key
            and c["queue_sha"] == sha(folder / "plan.json")
            and Path(c["campaign"]) == folder.parent.resolve() / "campaign.json"
            and admission.policy(c) == admission.policy(meta),
            "clock or input mismatch",
        )
        r.update(start=c["started_at"], deadline=c["deadline_at"])
    if not v.get("root"):
        require(v["status"] in FAILURES, "missing root")
        return r
    root = Path(v["root"])
    r.update(experiment=root.name, root=str(root))
    if not (root / "execution_audit.json").exists():
        require(v["status"] in FAILURES, "missing audit")
        return r
    verify_contract(root)
    record = read(root / "experiment.json")
    (row,) = record["cases"]
    done = v.get("done") or read(root / "cases" / row["name"] / "done.json")
    audit = read(root / "execution_audit.json")
    case = root / "cases" / row["name"]
    require(
        audit["passed"]
        and audit["cases"][row["name"]] == done == read(case / "done.json")
        and record["budget"]["trajectory"] == c
        and admission.frozen_policy(root) == admission.policy(meta)
        and row["raw_sha"] == key
        and row["source"] == r["source"]
        and row["source_token_copy"] == row["source_token_mix"] == 0,
        "case mismatch",
    )
    timing = read(root / "timing.json")
    r.update(
        steps=0,
        planning_s=timing["planning_freeze_s"],
        simulation_and_review_s=timing["simulation_and_review_s"],
        attempts=done["attempts"],
        invalid=len(list(case.glob("try*/invalid.json"))),
        source_frames=row["ticks"] - row["prefix"] - row["tail"],
        certified=bool(done["selected"]),
        end_reason=done["reason"],
        action_groups=len(done["groups"]),
        generated=0,
        source_token_copy=0,
        source_token_mixed=0,
        byte_equal=None,
        independent_replay_steps=0,
        file_replay_steps=0,
        direct_attempts=0,
        G_attempts=0,
        local_attempts=0,
        per_recipe=[],
    )
    results = sorted(case.glob("try*/result.json"))
    require(len(results) == done["attempts"], "attempt count")
    warnings = Counter()
    for f in results:
        a = read(f)
        pl = read(f.parent / "plan.json")
        phase = "local" if pl["recipe"] != "direct" else "direct" if pl["generated"] else "G"
        r[phase + "_attempts"] += 1
        r["steps"] += a["steps"]
        r["simulation_s"] += a["simulation_wall_s"]
        require(a["copied"] == a["mixed"] == 0, "token reuse")
        if pl["generated"]:
            r["generated"] += a["frames"]
            if "same_float32_bytes" in a:
                r["byte_equal"] = (r["byte_equal"] or 0) + a["same_float32_bytes"]
        if phase == "direct":
            r["direct"] = a["physical"]
            r["direct_quality"] = a["quality"]
        if a["physical"] and not r["first_physical"]:
            r["first_physical"] = phase
        r["physical"] |= a["physical"]
        r["quality"] |= a["quality"]
        r["base_accepted"] |= a["physical"] and a["quality"]
        if f.parent.name == done["selected"]:
            r.update(
                selected=str(f.parent),
                stage=phase,
                recipe=pl["recipe"],
                offset=pl["offset"],
                integration=a["integration_sha"],
            )
            replay = read(f.parent / "replay.json")
            require(
                admission.certified(a, replay, admission.policy(meta))
                and replay["exact"]
                and all(replay["matched"].values())
                and replay["integration_sha"] == a["integration_sha"]
                and a["accepted"]
                and admission.precheck_pass(a),
                "certification",
            )
            r.update(
                independent_replay_steps=replay["steps"],
                byte_equal_selected=a.get("same_float32_bytes"),
                wrist_p95_m=max(
                    side["p95"] for side in a["strict_precheck"]["metrics"]["wrist_m"].values()
                ),
                hand_p95_rad=max(
                    side["p95"] for side in a["strict_precheck"]["metrics"]["hand_rad"].values()
                ),
            )
        warnings.update(a.get("flags", []))
        warnings.update(a.get("strict_precheck", {}).get("issues", []))
        for k in (
            "carton_review",
            "carton_support",
            "basket_review",
            "cycle_review",
            "handle_phase",
            "can_fidelity",
        ):
            warnings.update(a.get(k, {}).get("warnings", a.get(k, {}).get("flags", [])))
    r["per_recipe"] = [(g["recipe"], g.get("status", "budget")) for g in done["groups"]]
    r["main_warnings"] = warnings.most_common(5)
    if not done["selected"]:
        r["failure"] = (
            "quality_or_support"
            if r["physical"]
            else done["groups"][0].get("status", "search_budget")
            if done["groups"]
            else "search_budget"
        )
    if v["status"] == "verified":
        check = Path(v["verification"])
        verify_contract(check)
        proof = read(check / "execution_audit.json")
        (x,) = proof["results"]
        require(
            proof["passed"]
            and x["match"]
            and x["accepted"]
            and x["integration"] == r["integration"] == v["integration"]
            and x["experiment"] == root.name
            and datetime.fromisoformat(read(check / "timing.json")["end"])
            <= datetime.fromisoformat(c["deadline_at"]),
            "late or invalid publication",
        )
        r.update(
            verification=str(check),
            package=proof["published"],
            file_replay_steps=x["steps"],
            rendering_s=read(Path(r["selected"]) / "video.json").get("render_s"),
        )
        if key in strict:
            st = strict[key]
            require(
                st["integration"] == x["integration"]
                and st["verification"] == str(check)
                and st["path"] == r["selected"]
                and st["root"] == proof["published"]
                and st["frames"] == x["frames"]
                and not st.get("proxy"),
                "strict key mismatch",
            )
            r.update(admitted=True, frames=x["frames"], admitted_stage=r["stage"])
            if admission.policy(meta) == admission.STRICT:
                r.update(strict=True, strict_stage=r["stage"])
        elif final and admission.policy(meta) == admission.STRICT:
            r["failure"] = "strict_index_excluded"
    elif final:
        require(key not in strict, "unverified publication")
    return r


def summarize(rows, wall):
    data = [r for r in rows if r["attempted"]]
    n = len(data)
    elapsed = [r["elapsed_s"] for r in data if r["elapsed_s"] is not None]
    sums = lambda k: sum(r.get(k, 0) or 0 for r in data)
    result = dict(
        valid=len(rows),
        dispatched=n + sum(r["status"] == "running" for r in rows),
        completed=n,
        statuses=dict(Counter(r["status"] for r in rows)),
        undispatched_reasons=dict(Counter(
            r.get("not_dispatched_reason", "unknown") for r in rows if r["status"] == "undispatched"
        )),
        failures=dict(Counter(r.get("failure") for r in data if r.get("failure"))),
        physical_increment={s: sum(r.get("first_physical") == s for r in data) for s in STAGES},
        admitted_increment={s: sum(r.get("admitted_stage") == s for r in data) for s in STAGES},
        strict_increment={s: sum(r.get("strict_stage") == s for r in data) for s in STAGES},
        mean_s=float(np.mean(elapsed)) if elapsed else None,
        p50_s=float(np.median(elapsed)) if elapsed else None,
        p95_s=float(np.percentile(elapsed, 95)) if elapsed else None,
    )
    for k in (
        "direct",
        "physical",
        "quality",
        "base_accepted",
        "certified",
        "verified",
        "strict",
        "admitted",
        "automatic",
        "attempts",
        "steps",
        "planning_s",
        "simulation_s",
        "simulation_and_review_s",
        "rendering_s",
        "independent_replay_steps",
        "file_replay_steps",
        "generated",
        "frames",
    ):
        result[k] = sums(k)
    for k in ("direct", "physical", "quality", "strict", "admitted", "automatic"):
        result[k + "_rate"] = result[k] / n if n else None
    for k in ("strict", "admitted", "frames"):
        result[k + "_hour"] = result[k] * 3600 / wall
    return result


def build(folder, final=False):
    meta = read(folder / "campaign.json")
    physical = admission.policy(meta) == admission.PHYSICAL
    index_name = "physical.json" if physical else "strict.json"
    require(
        sha(folder / "campaign.json") == (folder / "campaign.sha256").read_text()
        and sha(folder / "baseline.json") == meta.get("initial_index", meta.get("initial_strict")),
        "campaign drift",
    )
    baseline = read(folder / "baseline.json")
    known = {r["source_sha256"]: r["integration"] for r in baseline["train"]}
    require(
        len(known) == baseline["episodes"]
        and sum(r["frames"] for r in baseline["train"]) == baseline["frames"],
        "baseline",
    )
    strict = {}
    wall = time.monotonic() - meta["monotonic"]
    end = now()
    if final:
        finish = read(folder / "finished.json")
        wall = finish["elapsed"]
        end = finish["end"]
        require(
            wall <= 10800
            and sha(folder / index_name) == finish["physical_sha" if physical else "strict_sha"]
            and (physical or finish["strict_sha"] == sha(HERE / "strict.json")),
            "late or stale campaign index",
        )
        idx = read(folder / index_name)
        strict = {r["source_sha256"]: r for r in idx["train"] if r["source_sha256"] not in known}
        require(
            len(strict) + len(known) == idx["episodes"]
            and all(
                known.get(r["source_sha256"], r["integration"]) == r["integration"]
                for r in idx["train"]
            ),
            "baseline replaced",
        )
    entries = list(plans(folder))
    rows = [audit_job(p.parent, i, j, strict, meta, final) for p, i, j in entries]
    require(not set(known) & {r["raw_sha"] for r in rows}, "old source in queue")
    report = dict(
        campaign=meta["id"],
        admission=admission.policy(meta),
        start=meta["start"],
        end=end,
        wall_s=wall,
        final=final,
        baseline={"trajectories": len(known), "frames": baseline["frames"]},
        total=summarize(rows, wall),
        sources={},
        tasks={},
    )
    for field in ("source", "task"):
        for k in sorted(set(r[field] for r in rows)):
            report[field + "s"][k] = summarize([r for r in rows if r[field] == k], wall)
    if final:
        report["runtime"] = runtime_summary(rows)
        activity = sorted((datetime.fromisoformat(r[k]), delta)
                          for r in rows if r.get("start") and r.get("end")
                          for k, delta in (("start", 1), ("end", -1)))
        current = peak = 0
        for _, change in activity:
            current += change
            peak = max(current, peak)
        report["peak_concurrency"] = peak
        require(current == 0 and peak <= meta["workers"][1], "worker overlap")
        change = folder / "stop_grail.json"
        if change.exists():
            steering = read(folder / "dispatch_amendment.json")
            stop = read(change)
            require(
                steering["campaign"] == sha(folder / "campaign.json")
                and steering["stop_grail"] == sha(change)
                and steering["scheduler"] == sha(HERE / "tools/continue_campaign.py")
                and all(
                    datetime.fromisoformat(r["start"]) <= datetime.fromisoformat(stop["time"])
                    for r in rows if r["attempted"] and r["source"] == SOURCES["grail"]
                ),
                "dispatch amendment mismatch",
            )
            report["dispatch_amendment"] = dict(steering, time=stop["time"])
        report["historical_review_only"] = proxy_review()
        require(
            not {i["sha"] for i in report["historical_review_only"]} & (set(strict) | set(known)),
            "proxy entered training",
        )
        require(
            report["total"]["admitted"] == len(strict)
            and report["total"]["frames"] + baseline["frames"] == idx["frames"],
            "delta mismatch",
        )
        if not physical:
            shutil.copyfile(HERE / "catalog.json", folder / "catalog.json")
        seen = 0
        keep = []
        for r in idx["train"]:
            if r["source_sha256"] in strict:
                keep.append(dict(r, start=seen, stop=seen + r["frames"]))
                seen += r["frames"]
        new = dict(
            idx,
            train=keep,
            frames=seen,
            episodes=len(keep),
            by_task=dict(Counter(x["task"] for x in keep)),
            by_source=dict(Counter(x["source"] for x in keep)),
        )
        atomic(folder / ("new_" + index_name), new)
        from tools.dataset import TrainingFrames

        for f in (index_name, "new_" + index_name):
            if not read(folder / f)["train"]:
                continue
            db = TrainingFrames(folder / f)
            require(len(db) == read(folder / f)["frames"], "dataset length")
            for rec in db.rows:
                if rec["source_sha256"] in strict:
                    for ix in (rec["start"], rec["stop"] - 1):
                        require(db[ix]["action.motion_token"].shape[-1] == 64, "token shape")
        report["end_to_end_checks"] = True
    atomic(folder / ("summary.json" if final else "progress.json"), report)
    atomic(folder / ("trajectories.json" if final else "progress_rows.json"), rows)
    table(folder / ("trajectories.csv" if final else "progress.csv"), rows)
    print(end, report["total"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    build(args.folder.resolve(), args.final)
