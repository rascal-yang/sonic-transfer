"""Append-only batches, one monotonic campaign clock and a shared work-conserving pool."""

import argparse
import concurrent.futures as futures
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta
import psutil
import admission
import autoqueue as q
from sonic_transfer.common import ROOT, TZ, now, read, save, sha, require
from tools import expand

HERE = q.HERE
BUDGET = 10800
FINAL = 900
CODES = [
    "R02",
    "O03",
    "I04",
    "H01",
    "simple:approach",
    "simple:balanced",
    "simple:faucet",
    "grail:bottle",
]
BOOT = Path("/proc/sys/kernel/random/boot_id")
PINNED = [
    HERE / x
    for x in (
        "autoqueue.py",
        "efficiency_queue.py",
        "runner.py",
        "efficiency.py",
        "admission.py",
        "../multi/export_v22.py",
        "tools/physical_index.py",
        "tools/dataset.py",
        "tools/efficiency_report.py",
        "delivery/package.py",
        "delivery/verify.py",
        "flywheel",
        "tools/strict_index.py",
        "tools/expand.py",
    )
]


def initial():
    entries = expand.catalogue(CODES)
    keys = {v["raw_sha"] for rows in entries.values() for v in rows}
    batches = expand.plan(entries, expand.history(ROOT, keys), 10000)
    return q.jobs_for(batches), batches


def create(jobs, batches, policy=admission.PHYSICAL):
    t = time.monotonic()
    dt = datetime.now(TZ)
    folder = HERE / "queues" / (dt.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    folder.mkdir()
    baseline = HERE / "strict.json"
    if policy == admission.PHYSICAL and (HERE / "physical.json").exists():
        baseline = HERE / "physical.json"
    shutil.copyfile(baseline, folder / "baseline.json")
    save(folder / "screening.json", batches)
    meta = dict(
        id=folder.name,
        start=dt.isoformat(),
        monotonic=t,
        deadline=t + BUDGET,
        stop_dispatch=t + BUDGET - FINAL,
        stop_at=(dt + timedelta(seconds=BUDGET - FINAL)).isoformat(),
        end_by=(dt + timedelta(seconds=BUDGET)).isoformat(),
        boot=BOOT.read_text(),
        workers=[6, 12],
        limit_s=q.LIMIT,
        admission=policy,
        initial_index=sha(folder / "baseline.json"),
        hashes={str(p): sha(p) for p in PINNED},
    )
    save(folder / "campaign.json", meta)
    (folder / "campaign.sha256").write_text(sha(folder / "campaign.json"))
    save_batch(folder, "initial", jobs, {c: sha(expand.manifest(c)) for c in CODES})
    print("Campaign", folder, meta["start"], meta["end_by"], flush=True)
    return folder


def save_batch(folder, name, jobs, inputs):
    path = folder / name
    path.mkdir()
    campaign = folder / "campaign.json"
    plan = path / "plan.json"
    save(
        plan,
        dict(
            campaign=str(campaign),
            campaign_sha=sha(campaign),
            limit_s=q.LIMIT,
            inputs=inputs,
            expand_sha=sha(Path(expand.__file__)),
            scheduler_sha=sha(Path(q.__file__)),
            jobs=jobs,
        ),
    )
    (path / "plan.sha256").write_text(sha(plan))
    return plan


def event(folder, **fields):
    with (folder / "events.jsonl").open("a") as f:
        print(json.dumps(dict(at=now(), **fields)), file=f, flush=True)


def plans(folder):
    paths = [folder / "initial/plan.json", *sorted(folder.glob("extra_*/plan.json"))]
    seen = set()
    for p in paths:
        data = read(p)
        require(
            sha(p) == (p.parent / "plan.sha256").read_text()
            and data["campaign_sha"] == sha(folder / "campaign.json"),
            "plan drift",
        )
        for i, job in enumerate(data["jobs"]):
            key = job["row"]["raw_sha"]
            require(key not in seen, "duplicate campaign trajectory")
            seen.add(key)
            yield p, i, job


def recover(p, i):
    path = p.parent / f"{i:04}"
    if not path.exists() or (path / "result.json").exists():
        return
    state = path / "current.json"
    item = (
        read(state)
        if state.exists()
        else dict(job=i, selector=read(p)["jobs"][i]["row"]["selector"])
    )
    item.update(
        status="interrupted",
        end=now(),
        reason="worker exited without result; never replenish its 600s",
    )
    if "clock" in item:
        item["remaining_at_recovery_s"] = max(0, item["clock"]["deadline"] - time.monotonic())
    for stage, key in (("simulate", "root"), ("roundtrip", "verification")):
        log = path / (stage + ".log")
        if log.exists():
            try:
                item[key] = str(q.root_from(log))
            except ValueError:
                pass
    if "verification" in item:
        audit = Path(item["verification"]) / "execution_audit.json"
        if audit.exists():
            proof = read(audit)
            if proof["passed"] and Path(proof["published"]).is_dir():
                item.update(
                    status="verified",
                    interrupted_after_publication=True,
                    integration=proof["results"][0]["integration"],
                )
    q.atomic(path / "result.json", item)


def capacity(old, cpu, mem, completed):
    if mem < 10 or cpu > 90:
        return max(6, old - 2)
    if completed and cpu < 75 and mem > 16:
        return min(12, old + 2)
    return old


def execute(folder):
    meta = read(folder / "campaign.json")
    require(
        meta["boot"] == BOOT.read_text()
        and sha(folder / "campaign.json") == (folder / "campaign.sha256").read_text()
        and all(sha(p) == v for p, v in meta["hashes"].items())
        and meta.get("initial_index", meta.get("initial_strict")) == sha(folder / "baseline.json"),
        "resume clock or code drift",
    )
    if (folder / "finished.json").exists():
        return
    pending = []
    hashes = set()

    def load():
        for p, i, job in plans(folder):
            k = job["row"]["raw_sha"]
            if k in hashes:
                continue
            hashes.add(k)
            recover(p, i)
            if not (p.parent / f"{i:04}").exists():
                pending.append((p, i, sha(p)))

    load()
    stop = False

    def pause(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, pause)
    active = {}
    cap = 6
    stamp = time.monotonic()
    check = stamp
    completed = 0
    psutil.cpu_percent()
    event(
        folder, action="start_or_resume", pending=len(pending), remaining_s=meta["deadline"] - stamp
    )
    with futures.ThreadPoolExecutor(max_workers=12) as pool:
        while not stop and time.monotonic() < meta["stop_dispatch"] - 2:
            t = time.monotonic()
            if t - check >= 5 or not pending:
                check = t
                for f in sorted(folder.glob("inbox/*.json")):
                    if (folder / ("extra_" + f.stem)).exists():
                        continue
                    data = read(f)
                    jobs = [j for j in data if j["row"]["raw_sha"] not in hashes]
                    require(
                        all(j["bulk"] and j["code"] in ("mp", "grail", "loco") for j in jobs),
                        "extra scope",
                    )
                    if jobs:
                        save_batch(
                            folder, "extra_" + f.stem, jobs, {j["code"]: sha(f) for j in jobs}
                        )
                        load()
                        event(folder, action="append", count=len(jobs), manifest=f.name)
                if not pending and (folder / "sealed").exists():
                    break
            if t - stamp >= 60:
                cpu = psutil.cpu_percent()
                mem = psutil.virtual_memory().available / 2**30
                cap = capacity(cap, cpu, mem, completed)
                event(
                    folder,
                    action="capacity",
                    workers=cap,
                    cpu=cpu,
                    free_gib=mem,
                    completed=completed,
                    seconds=t - stamp,
                    pending=len(pending),
                    active=len(active),
                )
                stamp = t
                completed = 0
            while (
                pending
                and len(active) < cap
                and not stop
                and time.monotonic() < meta["stop_dispatch"] - 2
            ):
                p, i, pin = pending.pop(0)
                active[pool.submit(q.one, p, i, pin)] = (p, i)
            if not active:
                time.sleep(2)
                continue
            done, _ = futures.wait(active, timeout=3, return_when=futures.FIRST_COMPLETED)
            for f in done:
                p, i = active.pop(f)
                item = f.result()
                completed += 1
                event(folder, action="result", batch=p.parent.name, index=i, status=item["status"])
        for f in futures.as_completed(active):
            f.result()
    if stop:
        event(folder, action="paused", remaining_s=meta["deadline"] - time.monotonic())
        return
    event(folder, action="queue_closed", pending=len(pending))
    if admission.policy(meta) == admission.PHYSICAL:
        from tools.physical_index import publish

        publish(folder)
        return
    with (folder / "index.log").open("ab") as log:
        for cmd in (
            [HERE / "flywheel", "index"],
            [HERE / "flywheel", "coverage"],
            [HERE / "go", "tools/strict_index.py", "--check"],
        ):
            subprocess.run(
                cmd,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, HF_HUB_OFFLINE="1"),
                timeout=max(0, meta["deadline"] - time.monotonic()),
            )
    shutil.copyfile(HERE / "strict.json", folder / "strict.json")
    q.atomic(
        folder / "finished.json",
        dict(
            end=now(),
            elapsed=time.monotonic() - meta["monotonic"],
            strict_sha=sha(folder / "strict.json"),
        ),
    )


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission", choices=[admission.PHYSICAL, admission.STRICT])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    require(q.CLOCK not in os.environ and expand.KEY not in os.environ, "nested queue")
    with (HERE / "dojo_batch.py").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            require(args.run, "resume requires --run")
            folder = args.resume.resolve()
            require(not args.admission or args.admission == admission.policy(read(folder / "campaign.json")),
                    "cannot change admission on resume")
        else:
            policy = args.admission or admission.PHYSICAL
            print("Admission", policy, flush=True)
            jobs, batches = initial()
            print(
                "Preflight",
                len(jobs),
                {k: len(b["selected"]) for k, b in batches.items()},
                flush=True,
            )
            if not args.run:
                return
            # A previous campaign may have exhausted the initial cohort. Bulk inputs
            # can still be supplied via extend_campaign.py before the dispatch cutoff.
            folder = create(jobs, batches, policy)
        execute(folder)
