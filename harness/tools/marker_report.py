"""Verify O03 height, registration, and post-review continuations. No physics."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from proxy_variants import ROOT, DAY, frozen, read, check

RUNS = (
    "0726",
    "0726b",
    "0728",
    "0728b",
    "0729",
    "0730",
    "0731",
    "0734",
    "0735",
    "0736",
    "0737",
    "0738",
)


def summary():
    strict = read(ROOT / "strict.json")
    for k, h in strict["signatures"].items():
        check(sha256((ROOT / k).read_bytes()).hexdigest() == h, k)
    training = read(ROOT / "training.json")
    admitted = {v["integration"] for v in strict["train"]}
    rows = {v["integration"]: v for v in training["train"] + training["excluded"]}
    runs = {}
    for num in RUNS:
        p = DAY / ("20261214_" + num[:4] + "_humano_replay" + ("_02" if num.endswith("b") else ""))
        meta = read(p / "experiment.json")
        report = dict(
            timing=read(p / "timing.json"), baseline=meta["purpose"]["baseline_paths"], cases=[]
        )
        for name, result in frozen(p)["cases"].items():
            c = p / "cases" / name
            spec = read(c / "profile.json")
            check(result == read(c / "done.json"), c)
            trials = []
            versions = set()
            for f in sorted(c.glob("try*/result.json")):
                a = read(f)
                plan = read(f.parent / "plan.json")
                check(
                    a["status"] == "complete"
                    and a["steps"] == 4 * a["frames"]
                    and a["copied"] == a["mixed"] == a["same_float32_bytes"] == 0
                    and a["hand_sha"] == spec["hand_sha"],
                    f,
                )
                versions.add((a["token_sha"], a["hand_sha"]))
                t = {
                    k: a[k]
                    for k in (
                        "physical",
                        "quality",
                        "accepted",
                        "flags",
                        "max_clearance",
                        "contact_tail",
                        "contact_frames",
                        "hold_intervals",
                        "held_frames",
                        "end",
                        "steps",
                    )
                }
                t.update(
                    attempt=f.parent.name,
                    offset=plan["offset"],
                    external_N=a["metrics"]["external_peak"],
                    geometry=a.get("marker_geometry"),
                )
                if f.parent.name == result["selected"]:
                    r = read(f.parent / "replay.json")
                    key = a["integration_sha"]
                    check(
                        r["certified"]
                        and r["exact"]
                        and all(r["matched"].values())
                        and key == r["integration_sha"],
                        f,
                    )
                    v = rows[key]
                    verification = Path(v["verification"])
                    proof = frozen(verification)
                    check(
                        any(
                            x["match"]
                            and x["accepted"]
                            and x["integration"] == key
                            and x["frames"] == a["frames"]
                            for x in proof["results"]
                        ),
                        verification,
                    )
                    t.update(
                        verification=verification.name,
                        verification_timing=read(verification / "timing.json"),
                        geometry=v["marker"],
                        training_flags=v["flags"],
                        strict=key in admitted,
                        integration=key,
                    )
                trials.append(t)
            check(len(versions) == 1 and len(trials) == result["attempts"], c)
            profile = {
                k: spec[k]
                for k in (
                    "marker_height",
                    "late_z",
                    "fine_xy",
                    "thumb_amount",
                    "resume_marker",
                    "skip_sites",
                )
                if k in spec
            }
            if "resume_marker" in spec:
                source = Path(spec["resume_marker"])
                initial = read(source / "placement.json")["offsets"]
                check(
                    read(c / "placement.json")["offsets"]
                    == [initial[0]] + initial[1 + spec["skip_sites"] :],
                    c,
                )
            report["cases"].append(
                dict(
                    name=name,
                    commands=versions.pop(),
                    status=result,
                    settings=profile,
                    trials=trials,
                )
            )
        if (p / "comparison_video_sources.json").exists():
            videos = read(p / "comparison_video_sources.json")
            for video in videos:
                check(
                    Path(video["shallow"]).parent == p
                    and all(
                        sha256(Path(video[k]).read_bytes()).hexdigest() == video["sha256"]
                        for k in ("path", "shallow")
                    ),
                    p,
                )
            report["videos"] = videos
        runs[p.name] = report
    totals = Counter()
    for v in runs.values():
        for case in v["cases"]:
            for row in case["trials"]:
                totals.update(
                    attempts=1,
                    physical=int(row["physical"]),
                    quality=int(row["quality"]),
                    joint=int(row["accepted"]),
                    certified=int("verification" in row),
                    strict=int(row.get("strict", False)),
                )
    return dict(runs=runs, totals=totals)


if __name__ == "__main__":
    r = summary()
    (ROOT / "marker_recovery.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    print(r["totals"])
