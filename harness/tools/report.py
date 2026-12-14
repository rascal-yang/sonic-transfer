"""Roll up completed contracts without counting trials and controller variants as new demonstrations."""

from pathlib import Path
import json, csv, hashlib

here = Path(__file__).resolve().parents[1]
root = here.parents[1]


def read(p):
    return json.loads(p.read_text())


def collect():
    rows = []
    # A historical certificate alone cannot establish eligibility after an offline audit.
    manifest = here / "training.json"
    admitted = (
        {(a["experiment_id"], a["integration"]) for a in read(manifest)["train"]}
        if manifest.exists()
        else None
    )
    for p in sorted((root / "experiments").glob("????-??/??/*_humano_replay*")):
        if not (p / "execution_audit.json").is_file():
            continue
        meta = read(p / "experiment.json")
        if not meta["pipeline"]["entrypoint"].startswith("harness/go runner.py"):
            continue
        audit = read(p / "execution_audit.json")
        if not audit["passed"]:
            continue
        for name, expected in read(p / "contract.sha256").items():
            if hashlib.sha256((p / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(p)
        for r in meta["cases"]:
            case = p / "cases" / r["name"]
            done = read(case / "done.json")
            attempts = [read(f) for f in sorted(case.glob("try*/result.json"))]
            if (
                not attempts
                or len(attempts) != done["attempts"]
                or audit["cases"][r["name"]] != done
            ):
                raise ValueError(case)
            c = done["selected"]
            proof = read(case / c / "replay.json") if c else {}
            if c and not (proof["certified"] and all(proof["matched"].values())):
                raise ValueError(c)
            rows.append(
                dict(
                    experiment=p.name,
                    source=r["source"],
                    task=r["task"],
                    case=case.name,
                    episode=r["episode"],
                    sha256=r["raw_sha"],
                    proxy=r.get("proxy", False),
                    source_pose_verified="superseded"
                    if r["task"] == "bottle" and "grail_data" not in r
                    else "object_wxyz"
                    if r["task"] == "bottle"
                    else "",
                    trials=len(attempts),
                    invalid_resets=len(list(case.glob("try*/invalid.json"))),
                    complete=sum(a["status"] == "complete" for a in attempts),
                    task_pass=sum(a["physical"] for a in attempts),
                    quality_pass=sum(a["quality"] for a in attempts),
                    certified=bool(c),
                    in_training=(p.name, proof.get("integration_sha")) in admitted
                    if admitted is not None
                    else None,
                    selected=c,
                    steps=sum(a["steps"] for a in attempts) + proof.get("steps", 0),
                    motion_flags="|".join(
                        sorted({v for a in attempts for v in a.get("flags", [])})
                    ),
                    max_lift_m=max([a["max_lift"] for a in attempts if "max_lift" in a] or [None]),
                    evidence=str(case),
                )
            )
    return rows


if __name__ == "__main__":
    rows = collect()
    with (here / "cases.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for source, task in sorted(set((a["source"], a["task"]) for a in rows)):
        z = [a for a in rows if (a["source"], a["task"]) == (source, task)]
        print(
            source,
            task,
            "in training",
            len({a["sha256"] for a in z if a["in_training"]})
            if z[0]["in_training"] is not None
            else "unknown",
            "historically certified",
            len({a["sha256"] for a in z if a["certified"]}),
            "/",
            len({a["sha256"] for a in z}),
            sum(a["trials"] for a in z),
            "rollouts",
            sum(a["invalid_resets"] for a in z),
            "invalid",
        )
