"""Run first-exposure cohorts on independent 600-second clocks. Index validated exports once."""

import admission
import argparse, concurrent.futures as futures, fcntl, json, os, signal, subprocess, time, traceback, uuid
from datetime import datetime, timedelta
from pathlib import Path
from sonic_transfer.common import ROOT, TZ, read, save, sha, now, require

HERE = Path(__file__).resolve().parent
CLOCK = "FLYWHEEL_TRAJECTORY_CLOCK"
LIMIT = 600


def atomic(path, data):
    tmp = path.with_suffix(".writing")
    save(tmp, data)
    tmp.replace(path)


def binding(record, files):
    if CLOCK not in os.environ:
        return
    clock = json.loads(os.environ[CLOCK])
    plan = Path(clock["queue"])
    require(
        sha(plan) == clock["queue_sha"] and sha(Path(__file__)) == clock["scheduler_sha"],
        "queue drift",
    )
    data = read(plan)
    (case,) = record["cases"]
    job = data["jobs"][clock["job"]]
    require(
        job["row"]["raw_sha"] == case["raw_sha"] == clock["raw_sha"]
        and case["name"] == job["row"]["selector"].replace(":", "_", 1)
        and data["limit_s"] == LIMIT == clock["seconds"]
        and clock["deadline"] - clock["start"] == LIMIT
        and clock["start"] <= time.monotonic() < clock["deadline"],
        "clock or trajectory drift",
    )
    if data.get("campaign"):
        campaign = Path(data["campaign"])
        meta = read(campaign)
        require(
            sha(campaign) == data["campaign_sha"]
            and clock["campaign"] == str(campaign)
            and clock["start"] < meta["stop_dispatch"]
            and clock["deadline"] <= meta["deadline"]
            and clock.get("bulk") == job.get("bulk")
            and admission.policy(clock) == admission.policy(meta),
            "global clock drift",
        )
        files.append(campaign)
    files.append(plan)
    record["budget"]["trajectory"] = clock
    record["purpose"]["planned_changes"].append(
        "Queue scheduling only in addition to declared source changes. One clock of 600 seconds per source from process dispatch through verified export. Shared catalogue refresh and queue waiting excluded. Stop on certification or exhaustion, no automatic repeat. Concurrency per queue manifest."
    )
    record["purpose"]["known_confounders"].append(
        "Concurrent CPU jobs. No attribution of wall time to controller quality."
    )


def jobs_for(batches):
    plan = []
    for i in range(max((len(b["selected"]) for b in batches.values()), default=0)):
        for code, b in batches.items():
            if i < len(b["selected"]):
                plan.append(dict(code=code, row=b["selected"][i], screened=b["screened"]))
    require(len({j["row"]["raw_sha"] for j in plan}) == len(plan), "duplicate trajectory")
    return plan


def execute(cmd, log, env, deadline):
    if deadline <= time.monotonic():
        raise TimeoutError("no remaining trajectory budget")
    with log.open("xb") as f:
        p = subprocess.Popen(
            list(map(str, cmd)),
            cwd=HERE,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = p.wait(timeout=max(0, deadline - time.monotonic()))
        except BaseException as exc:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError("trajectory deadline") from exc
            raise
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)


def root_from(log):
    prefix = str(ROOT / "experiments") + "/"
    paths = [
        Path(x)
        for x in log.read_text(errors="replace").splitlines()
        if x.startswith(prefix) and " " not in x
    ]
    require(len(paths) == 1 and paths[0].is_dir(), "missing or ambiguous experiment ID")
    return paths[0]


def one(plan, i, plan_sha):
    from tools import expand
    import dojo_batch

    data = read(plan)
    job = data["jobs"][i]
    code = job["code"]
    row = job["row"]
    path = plan.parent / f"{i:04}"
    path.mkdir()
    out = dict(
        job=i, selector=row["selector"], raw_sha=row["raw_sha"], stages=[], status="technical_error"
    )
    clock = dict(
        queue=str(plan),
        queue_sha=plan_sha,
        job=i,
        raw_sha=row["raw_sha"],
        scheduler_sha=data["scheduler_sha"],
        seconds=LIMIT,
    )
    spec = dict(
        manifest=str(plan if job.get("bulk") else expand.manifest(code)),
        sha256=data["inputs"][code],
        code=code,
        first=row["rank"],
        count=1,
    )
    scope = dict(
        implementation=data["expand_sha"],
        code=code,
        sha256=spec["sha256"],
        selected=[row],
        screened=job["screened"],
    )
    t = time.monotonic()
    start = datetime.now(TZ)
    clock.update(
        start=t,
        deadline=t + LIMIT,
        started_at=start.isoformat(timespec="milliseconds"),
        deadline_at=(start + timedelta(seconds=LIMIT)).isoformat(timespec="milliseconds"),
    )
    env = {
        **os.environ,
        CLOCK: json.dumps(clock),
        dojo_batch.KEY: json.dumps(spec),
        expand.KEY: json.dumps(scope),
    }
    if data.get("campaign"):
        clock.update(campaign=data["campaign"], bulk=job.get("bulk"),
                     admission=admission.policy(read(data["campaign"])))
        require(
            sha(plan) == plan_sha and t < read(data["campaign"])["stop_dispatch"], "dispatch closed"
        )
        env[CLOCK] = json.dumps(clock)
        if job.get("bulk"):
            del env[dojo_batch.KEY], env[expand.KEY]
    out.update(clock=clock)

    def stage(name, cmd):
        mark = dict(name=name, started_at=now())
        out["stages"].append(mark)
        atomic(path / "current.json", out)
        log = path / (name + ".log")
        try:
            execute(cmd, log, env, clock["deadline"])
        finally:
            mark["ended_at"] = now()
        return log

    try:
        root = root_from(stage("simulate", [HERE / "go", "runner.py", row["selector"]]))
        out["root"] = str(root)
        audit = read(root / "execution_audit.json")
        require(audit["passed"] and len(audit["cases"]) == 1, "execution audit")
        done = audit["cases"][row["selector"].replace(":", "_", 1)]
        out.update(done=done)
        if done["selected"]:
            dest = HERE / "staging" / root.name
            stage("package", [HERE / "delivery/go", "package.py", root, dest])
            check = root_from(stage("roundtrip", [HERE / "delivery/go", "verify.py", dest]))
            evidence = read(check / "execution_audit.json")
            require(
                evidence["passed"]
                and Path(evidence["published"]).is_dir()
                and len(evidence["results"]) == 1
                and all(
                    x["match"] and x["accepted"] and x["experiment"] == root.name
                    for x in evidence["results"]
                ),
                "roundtrip",
            )
            out.update(
                verification=str(check),
                integration=evidence["results"][0]["integration"],
                status="verified",
            )
        else:
            out["status"] = done["reason"]
    except Exception as exc:
        out.update(
            status="timeout" if isinstance(exc, TimeoutError) else "technical_error",
            error=traceback.format_exc(),
        )
        if isinstance(exc, subprocess.CalledProcessError) and time.monotonic() >= clock["deadline"]:
            out["status"] = "timeout"
        if not out.get("root") and (path / "simulate.log").is_file():
            try:
                out["root"] = str(root_from(path / "simulate.log"))
            except ValueError:
                pass
    out.update(end=now(), elapsed_s=time.monotonic() - t)
    atomic(path / "result.json", out)
    (path / "current.json").unlink(missing_ok=True)
    print(out["end"], i, row["selector"], out["status"], out.get("root"), flush=True)
    return out


def launch(codes, count, workers, run):
    from tools import expand

    require(
        1 <= workers <= 12
        and len(set(codes)) == len(codes)
        and CLOCK not in os.environ
        and expand.KEY not in os.environ,
        "queue scope",
    )
    start = now()
    t = time.monotonic()
    with (HERE / "dojo_batch.py").open() as lock:
        if run:
            fcntl.flock(lock, fcntl.LOCK_EX)
        inputs = {c: sha(expand.manifest(c)) for c in codes}
        entries = expand.catalogue(codes)
        keys = {v["raw_sha"] for rows in entries.values() for v in rows}
        batches = expand.plan(entries, expand.history(ROOT, keys), count)
        jobs = jobs_for(batches)
        print("Planned", len(jobs), [v["row"]["selector"] for v in jobs], flush=True)
        if not run or not jobs:
            return
        folder = (
            HERE / "queues" / (datetime.now(TZ).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
        )
        folder.mkdir(parents=True)
        plan = folder / "plan.json"
        save(
            plan,
            dict(
                start=start,
                limit_s=LIMIT,
                workers=workers,
                inputs=inputs,
                expand_sha=sha(Path(expand.__file__)),
                scheduler_sha=sha(Path(__file__)),
                jobs=jobs,
                initial_strict=sha(HERE / "strict.json"),
            ),
        )
        print("Queue", folder, flush=True)
        pin = sha(plan)
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda i: one(plan, i, pin), range(len(jobs))))
        elapsed = time.monotonic() - t
        verified = [v for v in results if v["status"] == "verified"]
        aggregate = dict(
            start=start,
            finished_jobs=now(),
            queue_wall_s=elapsed,
            jobs=len(results),
            verified=len(verified),
            errors=[x["job"] for x in results if x.get("error")],
        )
        atomic(folder / "summary.json", aggregate)
        if verified:
            with (folder / "index.log").open("xb") as f:
                for command in ("index", "coverage"):
                    subprocess.run(
                        [HERE / "flywheel", command], stdout=f, stderr=subprocess.STDOUT, check=True
                    )
        strict = {v["integration"] for v in read(HERE / "strict.json")["train"]}
        admitted = [x["selector"] for x in verified if x["integration"] in strict]
        wall = time.monotonic() - t
        aggregate.update(
            end=now(), total_s=wall, strict=admitted, strict_per_hour=len(admitted) * 3600 / wall
        )
        atomic(folder / "summary.json", aggregate)
        print(aggregate, flush=True)
        require(not aggregate["errors"], "inspect technical or timeout records")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["campaign"]:
        from efficiency_queue import main

        main(sys.argv[2:])
        sys.exit(0)
    from tools.expand import MANIFESTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs="+", choices=MANIFESTS)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    launch(args.codes, args.count, args.workers, args.run)
