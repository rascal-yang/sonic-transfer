"""Read frozen GRAIL contracts and independent replay evidence. Write derived reports only."""

import csv, json, hashlib, subprocess
from datetime import datetime
from pathlib import Path
from report import collect, read, here, root

day = root / "experiments/2026-12/14"
batches = {
    "20261214_" + t + "_humano_replay" + s
    for t, s in [(t, "") for t in ("0340", "0341", "0342", "0344", "0346", "0348", "0353")]
    + [("0342", "_02")]
}
fault = day / "20261214_0345_humano_replay"


def verify(ok, p):
    if not ok:
        raise ValueError(p)


def video(p, entry):
    source, copy = map(Path, (entry["path"], entry["shallow"]))
    verify(
        copy.parent == p and copy.name.startswith(p.name[:13]) and entry["experiment"] == p.name,
        copy,
    )
    for f in (source, copy):
        verify(
            f.stat().st_size == entry["bytes"]
            and hashlib.sha256(f.read_bytes()).hexdigest() == entry["sha256"],
            f,
        )
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,nb_read_frames,duration,avg_frame_rate",
                "-of",
                "json",
                str(copy),
            ]
        )
    )["streams"][0]
    verify(all(entry[k] == v for k, v in probe.items()), copy)
    return entry


def main():
    disk = read(here / "training.json")
    entries = {v["path"]: v for v in disk["train"] + disk["excluded"]}
    times = {}
    out = []
    for r in collect():
        key = r["experiment"]
        if key not in batches:
            continue
        c = Path(r["evidence"])
        p = c.parents[1]
        verify(r["source"] == "NVIDIA-GRAIL" and r["complete"] == r["trials"], c)
        if key not in times:
            times[key] = dict(
                **read(p / "timing.json"),
                videos=[
                    video(p, item)
                    for f in sorted(p.glob("*video_sources*.json"))
                    for item in read(f)
                ],
            )
        attempts = [read(f) for f in sorted(c.glob("try*/result.json"))]
        direct = attempts[0]
        verify(
            direct["mode"] == "mode0 measured quaternion"
            and all(a["mode"] == "exact decoder replay" for a in attempts[1:]),
            c,
        )
        verify(
            all(
                a["token_sha"] == direct["token_sha"]
                and a["hand_sha"] == direct["hand_sha"]
                and a["copied"] == a["mixed"] == 0
                for a in attempts
            ),
            c,
        )
        verify(all(read(f)["reason"] == "overlap" for f in c.glob("try*/invalid.json")), c)
        r.update(
            joint_pass=sum(a["physical"] and a["quality"] for a in attempts),
            modes="|".join(dict.fromkeys(a["mode"] for a in attempts)),
            copied=0,
            mixed=0,
            source_token_equality="N/A (no source tokens supplied)",
            min_grip_N_physical=min(
                (a["metrics"]["grip_peak"] for a in attempts if a["physical"]), default=None
            ),
            reason=read(c / "done.json")["reason"],
            direct_impacts=json.dumps(direct["peak_impacts"], separators=(",", ":")),
        )
        if r["selected"]:
            trial = c / r["selected"]
            item = entries[str(trial)]
            v = Path(item["verification"])
            verify(
                read(v / "execution_audit.json")["passed"]
                and item["integration"] == read(trial / "replay.json")["integration_sha"],
                v,
            )
            times[v.name] = read(v / "timing.json")
            r.update(
                reason=item.get("reason", "train"),
                verification=v.name,
                **{k + "_p95": s["p95"] for k, s in item["deformation"].items()},
                **{k: val for k, val in item["bottle"].items() if k != "integration"},
                **{
                    k: val
                    for k, val in read(trial / "result.json")["metrics"].items()
                    if k.endswith("peak")
                },
            )
        out.append(r)
    verify({r["experiment"] for r in out} == batches, "missing experiment")
    error = read(fault / "technical_error.json")
    start = (fault / "started.txt").read_text().strip()
    times[fault.name] = dict(
        start=start,
        end=error["time"],
        error=error["stack"].strip().splitlines()[-1],
        simulation_s=0,
        rendering_s=0,
        planning_freeze_s=None,
        total_s=(
            datetime.fromisoformat(error["time"]) - datetime.fromisoformat(start)
        ).total_seconds(),
    )
    with (here / "grail_cases.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in out for k in r)))
        w.writeheader()
        w.writerows(out)
    (here / "grail_timing.json").write_text(
        json.dumps(dict(sorted(times.items())), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    for key in sorted(batches) + ["all"]:
        rows = [r for r in out if key == "all" or r["experiment"] == key]
        print(
            key,
            len(rows),
            *(
                sum(r[k] for r in rows)
                for k in (
                    "trials",
                    "invalid_resets",
                    "task_pass",
                    "quality_pass",
                    "joint_pass",
                    "certified",
                    "in_training",
                    "steps",
                )
            ),
        )


if __name__ == "__main__":
    main()
