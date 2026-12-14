"""Verify the additional adapters without stepping, then atomically enqueue by source."""

import sys, time, os, json, tempfile, argparse
from pathlib import Path
from itertools import zip_longest
from collections import defaultdict, Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import sha, read, save, require, ROOT
import autoqueue as q
from efficiency_queue import save_batch, plans
from tools.expand import history


def prior_mp():
    prior = {}
    for root in (ROOT / "experiments").glob("????-??/??/*_simple_transfer_v1*"):
        if not (root / "contract.sha256").exists():
            continue
        require(
            all(sha(root / p) == h for p, h in read(root / "contract.sha256").items()),
            "MP archive drift",
        )
        for p, h in read(root / "hashes.json").items():
            f = Path(p)
            if (
                f.name.startswith("episode_")
                and f.suffix == ".parquet"
                and (root / "cases" / str(int(f.stem.split("_")[-1])) / "done.json").is_file()
            ):
                prior[h] = root.name
    return prior


def weave(lanes):
    return [v for row in zip_longest(*lanes) for v in row if v]


def select(code, rows, seen):
    ordered = sorted(
        [r for r in rows if r["status"] == "eligible"],
        key=lambda r: (r["score"], r["frames"], r["selector"]),
    )
    if code != "mp":
        lanes = defaultdict(list)
        for r in ordered:
            name = r["selector"].split(":", 1)[1]
            lanes[name.split("__" if code == "grail" else "-")[0]].append(r)
        ordered = weave(lanes.values())
    jobs = []
    for r in ordered:
        k = r["raw_sha"]
        if k in seen:
            continue
        seen.add(k)
        jobs.append(
            dict(
                code=code,
                bulk=code,
                screened=[],
                signature=r["signature"],
                row=dict(rank=len(jobs) + 1, selector=r["selector"], raw_sha=k, score=r["score"]),
            )
        )
    return jobs


def dry(job, admission="strict"):
    import runner

    with tempfile.TemporaryDirectory(dir=q.HERE) as td:
        p = Path(td)
        t = time.monotonic()
        save(p / "campaign.json", dict(stop_dispatch=t + 9900, deadline=t + 10800, admission=admission))
        plan = save_batch(p, "initial", [job], {job["code"]: "dry_check"})
        os.environ[q.CLOCK] = json.dumps(
            dict(
                campaign=str(p / "campaign.json"),
                admission=admission,
                queue=str(plan),
                queue_sha=sha(plan),
                scheduler_sha=sha(Path(q.__file__)),
                start=t,
                deadline=t + 600,
                seconds=600,
                job=0,
                bulk=job["code"],
                raw_sha=job["row"]["raw_sha"],
            )
        )
        try:
            runner.freeze(p, [job["row"]["selector"]])
            print("PASS", job["row"]["selector"], flush=True)
        finally:
            del os.environ[q.CLOCK]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--codes", nargs="+", choices=("mp", "grail", "loco"), default=["mp", "grail", "loco"]
    )
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    p = args.folder.resolve()
    rows = {code: read(p / f"{code}_preflight.json") for code in args.codes}
    keys = {r["raw_sha"] for batch in rows.values() for r in batch}
    prior = prior_mp()
    seen = {job["row"]["raw_sha"] for _, _, job in plans(p)} | set(history(ROOT, keys)) | set(prior)
    sets = [select(c, v, seen) for c, v in rows.items()]
    jobs = weave(sets)
    print("New", Counter(j["code"] for j in jobs), flush=True)
    for group in sets:
        if not group:
            continue
        samples = [group[0]]
        if group[0]["code"] == "loco":
            samples = group[:3]
        for j in samples:
            dry(j, read(p / "campaign.json").get("admission", "strict"))
    if args.submit:
        require(
            len(args.codes) == 3 and time.monotonic() < read(p / "campaign.json")["stop_dispatch"],
            "dispatch window",
        )
        dest = p / "inbox/additional.json"
        dest.parent.mkdir(exist_ok=True)
        require(not dest.exists() and not (p / "sealed").exists(), "already submitted")
        save(
            p / "additional_selection.json",
            dict(
                history_mp=prior,
                hashes={c: sha(p / f"{c}_preflight.json") for c in args.codes},
                policy="After original cohort, round robin MP, GRAIL and Loco. Interleave bottle types or controller lanes within datasets. Rank by grasp arm proximity, bottle dimensions or lid reset distance. No physics outcomes in ranking.",
                code={
                    str(k): sha(k)
                    for k in (
                        Path(__file__),
                        q.HERE / "tools/bulk_screen.py",
                        q.HERE / "tools/bulk_sources.py",
                    )
                },
            ),
        )
        q.atomic(dest, jobs)
        (p / "sealed").touch(exist_ok=False)


if __name__ == "__main__":
    main()
