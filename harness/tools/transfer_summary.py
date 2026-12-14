"""Audit the follow-up Dojo physical campaigns and match each certificate to an export replay."""

from pathlib import Path
import hashlib, json
from report import collect, read
from lift_summary import day, write

batches = [
    "20261214_" + t + "_humano_replay" + suffix
    for t, suffix in (
        ("0057", ""),
        ("0059", ""),
        ("0101", ""),
        ("0104", ""),
        ("0104", "_02"),
        ("0106", ""),
        ("0110", ""),
        ("0113", ""),
    )
]


def require(ok, where):
    if not ok:
        raise ValueError(where)


def summarize():
    manifest = read(Path(__file__).resolve().parents[1] / "training.json")
    candidates = {
        r["path"]: r
        for r in manifest["train"] + manifest["excluded"]
        if r["experiment_id"] in batches
    }
    checks = set()
    rows = []
    for row in collect():
        if row["experiment"] not in batches:
            continue
        c = Path(row["evidence"])
        a = read(c / "try00/result.json")
        require(
            a["mode"] == "mode0 measured quaternion"
            and not any(a[k] for k in ("mixed", "copied", "same_float32_bytes")),
            c,
        )
        trials = [read(p) for p in sorted(c.glob("try*/result.json"))]
        require(
            all((t["token_sha"], t["hand_sha"]) == (a["token_sha"], a["hand_sha"]) for t in trials),
            c,
        )
        data = {
            k: row[k]
            for k in (
                "experiment",
                "case",
                "episode",
                "task",
                "sha256",
                "trials",
                "complete",
                "invalid_resets",
                "task_pass",
                "quality_pass",
                "certified",
                "steps",
                "motion_flags",
                "selected",
                "evidence",
            )
        }
        data.update(
            peak_clearance_m=max(t["max_clearance"] for t in trials),
            max_held_ticks=max(t.get("held_frames", 0) for t in trials),
            max_bilateral_ticks=max(t["lift_review"]["bilateral"]["ticks"] for t in trials),
            direct_external_N=a["metrics"]["external_peak"],
            min_external_N=min(t["metrics"]["external_peak"] for t in trials),
        )
        data.update(
            dx_m="",
            dy_m="",
            admission="",
            roundtrip="",
            last25_min_m="",
            last25_opposed="",
            delta_COM_mm="",
            delta_axis_deg="",
            final_held_ticks="",
        )
        if row["certified"]:
            p = c / row["selected"]
            replay = read(p / "replay.json")
            entry = candidates.pop(str(p))
            v = Path(entry["verification"])
            checks.add(v)
            proof = [json.loads(l) for l in (v / "results.jsonl").read_text().splitlines()]
            require(
                all(replay["matched"].values())
                and replay["integration_sha"] == entry["integration"]
                and any(
                    t["match"]
                    and t["accepted"]
                    and t["integration"] == entry["integration"]
                    and t["experiment"] == row["experiment"]
                    and t["episode"] == entry["episode"]
                    and t["dataset"] == entry["dataset"]
                    for t in proof
                ),
                p,
            )
            m = entry["marker"]
            xy = read(p / "plan.json")["offset"]
            first, end = m["hold_intervals"][-1]
            require(end == replay["frames"] and end - first >= 25, p)
            data.update(
                dx_m=xy[0],
                dy_m=xy[1],
                admission=entry.get("reason", "train"),
                roundtrip=v.name,
                last25_min_m=m["last_25_min_clearance_m"],
                last25_opposed=m["last_25_opposition_geometry"],
                delta_COM_mm=1000 * m["final_0_5s_wrist_relative_COM_delta_m"],
                delta_axis_deg=m["final_0_5s_wrist_relative_axis_delta_deg"],
                final_held_ticks=end - first,
            )
        rows.append(data)
    require(not candidates and {r["experiment"] for r in rows} == set(batches), "incomplete batch")
    timing = []
    for p in [*(day / name for name in batches), *sorted(checks)]:
        t = read(p / "timing.json")
        timing.append(
            dict(
                experiment=p.name,
                stage="verify" if p in checks else "run",
                start=t["start"],
                end=t["end"],
                **{
                    k: t.get(k, "unknown")
                    for k in (
                        "planning_s",
                        "preflight_s",
                        "planning_freeze_s",
                        "simulation_s",
                        "simulation_and_review_s",
                        "rendering_s",
                        "render_and_verify_s",
                        "total_s",
                    )
                },
            )
        )
        for name in ("video_sources.json", "comparison_video_sources.json"):
            if not (p / name).exists():
                continue
            for v in read(p / name):
                for key in ("path", "shallow"):
                    path = Path(v[key])
                    require(
                        path.is_relative_to(p)
                        and hashlib.sha256(path.read_bytes()).hexdigest() == v["sha256"],
                        path,
                    )
                require(Path(v["shallow"]).parent == p and v["experiment"] == p.name, p)
                timing.append(
                    dict(
                        experiment=p.name,
                        stage=Path(v["shallow"]).name,
                        start=v["start"],
                        end=v["end"],
                        planning_s="n/a",
                        preflight_s="n/a",
                        planning_freeze_s="n/a",
                        simulation_s=0,
                        simulation_and_review_s="n/a",
                        rendering_s=v.get("render_s", "unknown"),
                        render_and_verify_s=v.get("render_and_verify_s", "unknown"),
                        total_s=v.get("render_s", v.get("render_and_verify_s")),
                    )
                )
    write("transfer_cases.csv", rows)
    write("transfer_timing.csv", timing)
    for batch in batches:
        subset = [r for r in rows if r["experiment"] == batch]
        print(
            batch,
            *(
                sum(r[k] for r in subset)
                for k in (
                    "trials",
                    "complete",
                    "task_pass",
                    "quality_pass",
                    "certified",
                    "invalid_resets",
                )
            ),
            [r["case"] for r in subset if r["admission"] == "train"],
        )


if __name__ == "__main__":
    summarize()
