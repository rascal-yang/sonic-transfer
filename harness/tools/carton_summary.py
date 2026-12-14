"""Reconcile audited carton trials with actual training admission and per-stage timestamps."""

import json, hashlib
from pathlib import Path
from report import collect, read, here
from lift_summary import write


def main():
    manifest = read(here / "training.json")
    approved = {r["path"]: r for r in manifest["train"] if r["task"] == "carton"}
    rejected = {r["path"]: r for r in manifest["excluded"] if r["task"] == "carton"}
    output = []
    times = {}
    matched = set()
    checks = 0
    for r in collect():
        if r["task"] != "carton":
            continue
        c = Path(r["evidence"])
        batch = c.parents[1]
        if batch.name not in times:
            times[batch.name] = read(batch / "timing.json")
            for index in ["video_sources.json", "comparison_video_sources.json"]:
                if not (batch / index).exists():
                    continue
                videos = read(batch / index)
                for v in videos:
                    for k in ["path", "shallow"]:
                        if hashlib.sha256(Path(v[k]).read_bytes()).hexdigest() != v["sha256"]:
                            raise ValueError(v[k])
                times[batch.name][index] = videos
        trials = [read(p) for p in sorted(c.glob("try*/result.json"))]
        for a in trials:
            if a["status"] != "complete":
                continue
            if any(a[k] for k in ("copied", "mixed", "same_float32_bytes")) or any(
                a[k] != trials[0][k] for k in ("hand_sha", "token_sha")
            ):
                raise ValueError(c)
            checks += 1
        item = {}
        if r["selected"]:
            p = str(c / r["selected"])
            item = approved.get(p) or rejected.get(p)
            if not item or item["integration"] != read(Path(p) / "replay.json")["integration_sha"]:
                raise ValueError(p)
            matched.add(p)
            v = Path(item["verification"])
            times[v.name] = read(v / "timing.json")
        output.append(
            dict(
                **{
                    k: r[k]
                    for k in (
                        "experiment",
                        "case",
                        "episode",
                        "sha256",
                        "trials",
                        "invalid_resets",
                        "complete",
                        "task_pass",
                        "quality_pass",
                        "certified",
                        "selected",
                        "steps",
                    )
                },
                task_and_quality=sum(a["accepted"] for a in trials),
                training=bool(item and item["path"] in approved),
                exclusion="|".join(item.get("flags", [])) or item.get("reason", ""),
                max_bilateral=max(
                    [a.get("lift_review", {}).get("bilateral", {}).get("ticks", 0) for a in trials]
                ),
                evidence=str(c),
            )
        )
    if matched != set(approved) | set(rejected):
        raise ValueError("unmatched carton evidence")
    write("carton_cases.csv", output)
    (here / "carton_timing.json").write_text(json.dumps(times, indent=2, ensure_ascii=False) + "\n")
    print(
        checks,
        "complete",
        len(set(r["sha256"] for r in output)),
        "sources",
        len(approved),
        "trained",
        len(rejected),
        "excluded after certification",
    )
    for r in output:
        if r["experiment"] >= "20261214_0137":
            print(
                r["experiment"],
                r["case"],
                r["trials"],
                r["task_pass"],
                r["task_and_quality"],
                r["training"],
            )


if __name__ == "__main__":
    main()
