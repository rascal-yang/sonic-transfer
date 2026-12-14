"""Drain the original dispatcher and fill free slots under a user-authorized source exclusion."""

import sys, time, os, fcntl, signal, subprocess, shutil, json
import concurrent.futures as futures
from pathlib import Path
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_queue import plans, capacity, event, HERE, BOOT, read, sha, require, now, q


def resume(folder):
    m = read(folder / "campaign.json")
    change = read(folder / "stop_grail.json")
    pid = change["pid"]
    require(
        m["boot"] == BOOT.read_text()
        and sha(folder / "campaign.json") == (folder / "campaign.sha256").read_text()
        and all(sha(k) == v for k, v in m["hashes"].items())
        and (folder / "sealed").exists()
        and not (folder / "finished.json").exists(),
        "clock or scope changed",
    )
    active = [folder / "extra_additional" / k for k in change["active"]]
    manifest = folder / "dispatch_amendment.json"
    payload = dict(
        scheduler=sha(Path(__file__)),
        stop_grail=sha(folder / "stop_grail.json"),
        campaign=sha(folder / "campaign.json"),
        codes=["mp", "loco"],
        rule="No new GRAIL jobs. Keep all in-flight jobs. No clock reset. Up to 12 slots across both dispatchers. All case inputs, certification and budgets unchanged.",
    )
    if not manifest.exists():
        q.atomic(manifest, payload)
    require(read(manifest) == payload, "steering drift")
    pending = []
    for p, i, job in plans(folder):
        path = p.parent / f"{i:04}"
        if path.exists():
            if path not in active:
                require((path / "result.json").exists(), "orphan " + str(path))
            continue
        if job["code"] in payload["codes"]:
            pending.append((p, i, sha(p)))
        else:
            require(job["code"] == "grail", "unexpected pending source")
    event(folder, action="steering", policy=sha(manifest), pending=len(pending))
    locked = False
    poolstate = {}
    start = time.monotonic()
    complete = 0
    cap = 12
    psutil.cpu_percent()
    stop = False

    def pause(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, pause)
    signal.signal(signal.SIGINT, pause)
    with (
        (HERE / "dojo_batch.py").open() as gate,
        futures.ThreadPoolExecutor(max_workers=12) as pool,
    ):
        while pending and time.monotonic() < m["stop_dispatch"] - 2 and not stop:
            draining = [k for k in active if not (k / "result.json").exists()]
            if not locked:
                if not draining:
                    fcntl.flock(gate, fcntl.LOCK_EX)
                    locked = True
                else:
                    require(Path(f"/proc/{pid}").exists(), "missing draining scheduler")
                    require(
                        not any(
                            (folder / "extra_additional" / f"{i:04}").is_dir()
                            for i in range(187, 570, 3)
                        ),
                        "unexpected GRAIL dispatch",
                    )
            if time.monotonic() - start >= 60:
                cpu = psutil.cpu_percent()
                mem = psutil.virtual_memory().available / 2**30
                cap = capacity(cap, cpu, mem, complete)
                event(
                    folder,
                    action="capacity",
                    workers=cap,
                    cpu=cpu,
                    free_gib=mem,
                    completed=complete,
                    seconds=time.monotonic() - start,
                    pending=len(pending),
                    active=len(draining) + len(poolstate),
                )
                start = time.monotonic()
                complete = 0
            while (
                pending
                and len(poolstate) + len(draining) < cap
                and time.monotonic() < m["stop_dispatch"] - 2
                and not stop
            ):
                p, i, pin = pending.pop(0)
                poolstate[pool.submit(q.one, p, i, pin)] = (p, i)
            if not poolstate:
                time.sleep(1)
                continue
            done, _ = futures.wait(poolstate, timeout=2, return_when=futures.FIRST_COMPLETED)
            for fut in done:
                p, i = poolstate.pop(fut)
                result = fut.result()
                event(
                    folder, action="result", batch=p.parent.name, index=i, status=result["status"]
                )
                complete += 1
        for fut in futures.as_completed(poolstate):
            p, i = poolstate[fut]
            event(
                folder, action="result", batch=p.parent.name, index=i, status=fut.result()["status"]
            )
        if stop:
            return
        if not locked:
            fcntl.flock(gate, fcntl.LOCK_EX)
        require(all((k / "result.json").exists() for k in active), "unfinished original wave")
        event(folder, action="queue_closed", pending=len(pending), suppressed_source="grail")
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
                    timeout=max(0, m["deadline"] - time.monotonic()),
                )
        shutil.copyfile(HERE / "strict.json", folder / "strict.json")
        q.atomic(
            folder / "finished.json",
            dict(
                end=now(),
                elapsed=time.monotonic() - m["monotonic"],
                strict_sha=sha(folder / "strict.json"),
            ),
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    with (folder / "stop_grail.json").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume(folder)
