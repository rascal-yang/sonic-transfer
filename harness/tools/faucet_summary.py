"""Regenerate SIMPLE-Teleop per-attempt evidence and time inventory, without physics."""

from pathlib import Path
import csv, json, hashlib
from report import collect, read, here


def require(x, p):
    if not x:
        raise ValueError(p)


def main():
    rows = []
    times = {}
    train = read(here / "training.json")
    choices = {r["path"]: r for r in train["train"] + train["excluded"] if r["task"] == "faucet"}
    for case in collect():
        if case["task"] != "faucet" or case["source"] != "SIMPLE-Teleop":
            continue
        c = Path(case["evidence"])
        p = c.parents[1]
        if p.name not in times:
            times[p.name] = dict(**read(p / "timing.json"), videos=[])
            for f in sorted(p.glob("*video_sources*.json")):
                for video in read(f):
                    for key in ("shallow", "path"):
                        path = Path(video[key])
                        require(
                            path.stat().st_size == video["bytes"]
                            and hashlib.sha256(path.read_bytes()).hexdigest() == video["sha256"],
                            path,
                        )
                    times[p.name]["videos"].append(video)
        cfg = read(c / "profile.json")
        direct = read(c / "try00/result.json")
        require(direct["mode"] == "mode0 measured quaternion", c)
        for path in sorted(c.glob("try*/result.json")):
            p = path.parent
            a = read(path)
            require(
                a["copied"] == a["mixed"] == 0
                and (p.name == "try00" or a["mode"] == "exact decoder replay"),
                p,
            )
            if a["status"] == "complete":
                require(
                    a["hand_sha"] == cfg["hand_sha"] and a["token_sha"] == direct["token_sha"], p
                )
            selected = p.name == case["selected"]
            train_record = choices.get(str(p))
            require(selected == bool(train_record), p)
            why = None
            if selected:
                v = Path(train_record["verification"])
                audit = read(v / "execution_audit.json")
                require(
                    audit["passed"]
                    and any(
                        r["match"] and r["integration"] == a["integration_sha"]
                        for r in audit["results"]
                    )
                    and train_record["integration"] == a["integration_sha"]
                    and read(p / "replay.json")["matched"]["lever"],
                    v,
                )
                times[v.name] = read(v / "timing.json")
                why = train_record.get("reason", "train")
            x, y = read(p / "plan.json")["offset"]
            rows.append(
                dict(
                    experiment=case["experiment"],
                    source=cfg["episode"],
                    case=c.name,
                    attempt=p.name,
                    robot_dx=x,
                    robot_dy=y,
                    certified=selected,
                    decision=why,
                    **{
                        k: a.get(k)
                        for k in (
                            "status",
                            "steps",
                            "mode",
                            "token_sha",
                            "hand_sha",
                            "copied",
                            "mixed",
                            "physical",
                            "quality",
                            "accepted",
                            "flags",
                            "end",
                            "native_frames",
                            "started_at",
                            "ended_at",
                            "simulation_wall_s",
                        )
                    },
                    **{
                        k: a.get("lever", {}).get(k)
                        for k in ("first", "lever_ticks", "pre_motion", "tail_speed")
                    },
                    **{
                        k: a.get("metrics", {}).get(k)
                        for k in ("grip_peak", "external_peak", "self_peak")
                    },
                    **{
                        k + "_p95": a.get("deformation", {}).get(k, {}).get("p95")
                        for k in ("joints_rad", "wrist_local_m", "path_m", "hand_rad")
                    },
                    evidence=str(path),
                )
            )
    with (here / "faucet_trials.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (here / "faucet_timing.json").write_text(
        json.dumps(dict(sorted(times.items())), indent=2, ensure_ascii=False) + "\n"
    )
    print(
        "attempts",
        len(rows),
        {
            k: sum(r[k] for r in rows)
            for k in ("physical", "quality", "accepted", "certified", "steps")
        },
    )


if __name__ == "__main__":
    main()
