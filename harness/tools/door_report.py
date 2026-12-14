"""Verify paired I04 attempts, exact replay, HUMANO export and video copies. No simulation."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from proxy_variants import DAY, ROOT, check, frozen, read


def review():
    timing, sources, videos, cases, exports = {}, {}, [], [], {}
    train = {x["integration"]: x for x in read(ROOT / "training.json")["train"]}
    keep = {x["integration"] for x in read(ROOT / "contact_quality.json")["rows"] if x["keep"]}
    for t in ("0702", "0705"):
        p = DAY / f"20261214_{t}_replay_v22_check"
        timing[p.name] = read(p / "timing.json")
        for x in frozen(p)["results"]:
            check(x["accepted"] and x["match"], p)
            exports[x["integration"]] = p.name
    for t in ("0700", "0704", "0707"):
        p = DAY / f"20261214_{t}_humano_replay"
        timing[p.name] = read(p / "timing.json")
        for name, status in frozen(p)["cases"].items():
            c = p / "cases" / name
            ep = read(c / "profile.json")["episode"]
            results = {f.parent.name: read(f) for f in sorted(c.glob("try*/result.json"))}
            check(
                len(results) == status["attempts"]
                and len({(v["token_sha"], v["hand_sha"]) for v in results.values()}) == 1,
                c,
            )
            rows = []
            for k, v in results.items():
                check(v["copied"] == v["mixed"] == v["same_float32_bytes"] == 0, c / k)
                if t == "0700":
                    sources[ep, k] = v
                if t == "0704":
                    base = sources[ep, k]
                    check(
                        base["initial_sha"] == v["initial_sha"]
                        and base["hand_sha"] != v["hand_sha"],
                        c / k,
                    )
                row = {
                    j: v[j]
                    for j in (
                        "physical",
                        "quality",
                        "flags",
                        "frames",
                        "initial_sha",
                        "integration_sha",
                        "warehouse",
                    )
                }
                row.update(
                    trial=k,
                    grip_N=v["metrics"]["grip_peak"],
                    external_N=v["metrics"]["external_peak"],
                    phase=v["handle_phase"],
                    bilateral=v.get("door_fidelity"),
                )
                if k == status["selected"]:
                    r = read(c / k / "replay.json")
                    key = v["integration_sha"]
                    check(
                        v["accepted"]
                        and r["integration_sha"] == key
                        and r["certified"]
                        and r["exact"]
                        and all(r["matched"].values()),
                        c / k,
                    )
                    row.update(
                        verification=exports.pop(key),
                        in_training=key in train,
                        strict=key in train and key in keep,
                    )
                    if t == "0704":
                        check(
                            row["strict"]
                            and train[key]["source_id"] == name
                            and not row["bilateral"]["flags"]
                            and not row["phase"]["warnings"],
                            c / k,
                        )
                rows.append(row)
            cases.append(
                dict(
                    experiment=p.name,
                    case=name,
                    status=status,
                    physical=sum(x["physical"] for x in rows),
                    issues=Counter(
                        flag for x in rows for flag in x["warehouse"]["warnings"] + x["flags"]
                    ),
                    trials=rows,
                )
            )
        index = p / "comparison_video_sources.json"
        if index.exists():
            for video in read(index):
                check(
                    Path(video["shallow"]).parent == p
                    and all(
                        sha256(Path(video[k]).read_bytes()).hexdigest() == video["sha256"]
                        for k in ("path", "shallow")
                    ),
                    index,
                )
                videos.append(video)
    check(not exports and len(videos) == 3 and len(cases) == 10, DAY)
    return dict(timing=timing, cases=cases, videos=videos)


if __name__ == "__main__":
    report = review()
    (ROOT / "warehouse_transfer.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n"
    )
    for x in report["cases"]:
        print(x["case"], x["physical"], len(x["trials"]), x["status"]["selected"])
