"""Summarize H04 trials per source, never combining task and shape from different trials."""

from pathlib import Path
import json, csv, sys, hashlib, os, tempfile
from collections import Counter

here = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def collect(root):
    audit = read(root / "execution_audit.json")
    if not audit["passed"]:
        raise ValueError("audit")
    for name, h in read(root / "contract.sha256").items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != h:
            raise ValueError("contract")
    for row in read(root / "experiment.json")["cases"]:
        if row["task"] != "washer":
            continue
        c = root / "cases" / row["name"]
        done = read(c / "done.json")
        files = sorted(c.glob("try*/result.json"))
        if (
            done != audit["cases"][c.name]
            or len(files) != done["attempts"]
            or files[0].parent.name != "try00"
        ):
            raise ValueError(c)
        xs = [read(p) for p in files]
        choice = done["selected"]
        if choice:
            replay = read(c / choice / "replay.json")
            if not (replay["certified"] and all(replay["matched"].values())):
                raise ValueError(choice)
        direct = xs[0]
        opened = [a for a in xs if a["physical"]]
        near = [a for a in opened if set(a["flags"]) <= {"hand_rad", "grip_peak"}]
        flags = Counter(flag for a in opened for flag in a["flags"])
        yield dict(
            batch=root.name,
            source=row["episode"],
            raw_sha=row["raw_sha"],
            case=c.name,
            frames=row["ticks"],
            attempts=len(xs),
            invalid=len(list(c.glob("try*/invalid.json"))),
            complete=sum(a["status"] == "complete" for a in xs),
            task=len(opened),
            quality=sum(a["quality"] for a in xs),
            joint_pass=sum(a["physical"] and a["quality"] for a in xs),
            cert=choice or "",
            direct_task=int(direct["physical"]),
            direct_quality=int(direct["quality"]),
            direct_hand_p95=direct.get("deformation", {}).get("hand_rad", {}).get("p95"),
            min_hand_p95_on_success=min(
                (a["deformation"]["hand_rad"]["p95"] for a in opened), default=None
            ),
            min_grip_on_success=min((a["metrics"]["grip_peak"] for a in opened), default=None),
            failure_flags_on_success=json.dumps(flags, sort_keys=True),
            hand_recovery_eligible=bool(near and not choice),
            matched_token_bytes=direct["same_float32_bytes"],
            copied=direct["copied"],
            mixed=direct["mixed"],
            steps=sum(a["steps"] for a in xs) + (replay["steps"] if choice else 0),
            evidence=str(c),
        )


def summarize(groups):
    all_rows = []
    for group in groups:
        rows = sorted(collect(group), key=lambda r: r["source"])
        if len(rows) != len({r["raw_sha"] for r in rows}):
            raise ValueError("duplicate")
        all_rows.extend(rows)
        print(group.name, len(rows), "episodes")
        for k in [
            "attempts",
            "invalid",
            "complete",
            "task",
            "quality",
            "joint_pass",
            "cert",
            "direct_task",
            "direct_quality",
            "hand_recovery_eligible",
            "copied",
            "mixed",
            "matched_token_bytes",
            "steps",
        ]:
            values = [r[k] for r in rows]
            print(
                k,
                sum(map(bool, values)),
                sum(values) if k != "cert" else [r["source"] for r in rows if r[k]],
            )
        print(
            "flags on physical passes",
            sum((Counter(json.loads(r["failure_flags_on_success"])) for r in rows), Counter()),
        )
    if all_rows:
        with tempfile.NamedTemporaryFile("w", dir=here, delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0])
            writer.writeheader()
            writer.writerows(all_rows)
        os.replace(f.name, here / "washer_cases.csv")


if __name__ == "__main__":
    summarize([Path(v).resolve() for v in sys.argv[1:]])
