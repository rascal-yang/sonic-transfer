"""Rebuild the recorded Dojo lift cohort tables offline. No physics integration."""

from pathlib import Path
import csv, hashlib
from report import collect, read, here, root

day = root / "experiments/2026-12/14"
ids = [
    "20261214_" + x + "_humano_replay"
    for x in "0027 0031 0032 0034 0036 0038 0040 0041 0043 0046".split()
]
check = "20261214_0046_replay_v22_check"


def write(name, rows):
    with (here / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = []
    for r in collect():
        if r["experiment"] not in ids:
            continue
        case = Path(r["evidence"])
        direct = read(case / "try00/result.json")
        attempts = [read(p) for p in sorted(case.glob("try*/result.json"))]
        if direct["mode"] != "mode0 measured quaternion" or any(
            direct[k] for k in ("copied", "mixed", "same_float32_bytes")
        ):
            raise ValueError(case)
        if any(
            (a["token_sha"], a["hand_sha"]) != (direct["token_sha"], direct["hand_sha"])
            for a in attempts
        ):
            raise ValueError(case)
        rows.append(
            dict(
                **{
                    k: r[k]
                    for k in (
                        "experiment",
                        "case",
                        "episode",
                        "task",
                        "sha256",
                        "trials",
                        "complete",
                        "quality_pass",
                        "task_pass",
                        "certified",
                        "steps",
                    )
                },
                max_clearance_m=max(a["max_clearance"] for a in attempts),
                max_cumulative_held_ticks=max(a.get("held_frames", 0) for a in attempts)
                if r["task"] == "marker"
                else "",
                max_bilateral_ticks=max(a["lift_review"]["bilateral"]["ticks"] for a in attempts)
                if r["task"] == "carton"
                else "",
                max_terminal_bilateral_ticks=max(a.get("both_tail", 0) for a in attempts)
                if r["task"] == "carton"
                else "",
                motion_flags=r["motion_flags"],
                evidence=r["evidence"],
            )
        )
    if set(r["experiment"] for r in rows) != set(ids):
        raise ValueError("incomplete audits")
    timing = []
    for name in [*ids, check]:
        t = read(day / name / "timing.json")
        timing.append(
            dict(
                experiment=name,
                stage="export check" if name == check else "batch",
                start=t["start"],
                end=t["end"],
                **{
                    k: t.get(k, "unknown")
                    for k in (
                        "planning_freeze_s",
                        "planning_s",
                        "preflight_s",
                        "simulation_and_review_s",
                        "simulation_s",
                        "rendering_s",
                        "render_and_verify_s",
                        "total_s",
                    )
                },
            )
        )
    for filename in ("video_sources.json", "comparison_video_sources.json"):
        (v,) = read(day / ids[-1] / filename)
        for key in ("path", "shallow"):
            if hashlib.sha256(Path(v[key]).read_bytes()).hexdigest() != v["sha256"]:
                raise ValueError(v[key])
        timing.append(
            dict(
                experiment=ids[-1],
                stage=filename,
                start=v["start"],
                end=v["end"],
                planning_freeze_s="n/a",
                planning_s="n/a",
                preflight_s="n/a",
                simulation_and_review_s="n/a",
                simulation_s=0,
                rendering_s=v.get("render_s", "unknown"),
                render_and_verify_s=v.get("render_and_verify_s", "unknown"),
                total_s=v.get("render_s", v.get("render_and_verify_s")),
            )
        )
    write("lift_cases.csv", rows)
    write("lift_timing.csv", timing)
    for task in ("marker", "carton"):
        subset = [r for r in rows if r["task"] == task]
        print(
            task,
            len(subset),
            {
                k: sum(r[k] for r in subset)
                for k in ("trials", "complete", "quality_pass", "task_pass", "certified", "steps")
            },
            max(r["max_terminal_bilateral_ticks"] for r in subset),
        )


if __name__ == "__main__":
    main()
