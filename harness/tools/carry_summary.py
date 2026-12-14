"""Check the matched bag trials, preserve rejections, and select review material offline."""

import hashlib, json
from pathlib import Path
from report import collect, read, here
from lift_summary import write

cohort = {
    "20261213_2346_humano_replay": ["bag_land60"],
    "20261214_0124_humano_replay": ["bag_hang40", "bag_hang50"],
    "20261214_0125_humano_replay": ["bag_hang45", "bag_hang55"],
    "20261214_0128_humano_replay": ["bag_settle45", "bag_settle80"],
}


def check(ok, path):
    if not ok:
        raise ValueError(path)


def main():
    index = read(here / "review_catalog.json")
    review = {x["path"]: x for x in index["new"] + index["duplicates"]}
    train = {x["integration"] for x in read(here / "training.json")["train"]}
    rows, timings, certified = [], {}, []
    match = set()
    for row in collect():
        if row["case"] not in cohort.get(row["experiment"], []):
            continue
        case = Path(row["evidence"])
        folder = case.parents[1]
        timings[folder.name] = read(folder / "timing.json")
        start = read(case / "try00/result.json")
        checks = ("copied", "mixed", "same_float32_bytes")
        check(
            "mode0 measured quaternion" in start["mode"] and not any(start[k] for k in checks), case
        )
        for path in case.glob("try*/result.json"):
            item = read(path)
            check(
                all(start[k] == item[k] for k in ("token_sha", "hand_sha"))
                and not any(item[k] for k in checks),
                path,
            )
        trial = case / "try11"
        data = read(trial / "result.json")
        grip = data["grip_review"]
        tilt = grip["tilt"] if "tilt" in grip else review[str(trial)]["review"]["bag"]
        plan = read(trial / "plan.json")
        match.add((row["sha256"], data["hand_sha"], data["initial_sha"], tuple(plan["offset"])))
        check(row["selected"] in (None, "try11"), case)
        if row["certified"]:
            entry = review[str(trial)]
            check(
                entry["split"] == "review"
                and entry["integration"] == data["integration_sha"]
                and entry["integration"] not in train
                and entry["review"]["training_allowed"] is False,
                trial,
            )
            verify = Path(entry["verification"])
            check(
                read(Path(entry["root"]) / "verification.json")["experiment"] == str(verify), verify
            )
            timings[verify.name] = read(verify / "timing.json")
            certified.append(entry)
        rows.append(
            dict(
                **{
                    k: row[k]
                    for k in (
                        "experiment",
                        "case",
                        "trials",
                        "task_pass",
                        "quality_pass",
                        "certified",
                        "steps",
                    )
                },
                matched_trial=str(trial),
                physical=data["physical"],
                quality=data["quality"],
                flags="|".join(data["flags"]),
                joint_p95=data["deformation"]["joints_rad"]["p95"],
                inverted_s=tilt["below_horizontal_frames"] / 50,
                max_deg=tilt["max_tilt_deg"],
                wall_m=grip["geometry"]["frozen_wall_m"],
                drift_m=grip["geometry"]["drift_m"],
            )
        )
    check(len(rows) == sum(map(len, cohort.values())) and len(match) == 1, match)

    def rank(e):
        r = e["review"]
        return (
            r["bag"]["below_horizontal_frames"],
            r["carry"]["carry_other_robot_ticks"],
            r["bag"]["max_tilt_deg"],
        )

    best = min(certified, key=rank)
    path = Path(best["path"]).parents[2]
    videos = []
    for file in ("video_sources.json", "comparison_video_sources.json"):
        for v in read(path / file):
            for k in ("path", "shallow"):
                check(hashlib.sha256(Path(v[k]).read_bytes()).hexdigest() == v["sha256"], v[k])
            videos.append(v)
    write("carry_cases.csv", rows)
    (here / "carry_review.json").write_text(
        json.dumps(
            dict(
                training_allowed=False,
                scope="episode 46 matched try11 only",
                ranking=["below_horizontal_frames", "carry_other_robot_ticks", "max_tilt_deg"],
                preferred=best["path"],
                certified=[x["path"] for x in certified],
                timing=timings,
                videos=videos,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(best["path"])


if __name__ == "__main__":
    main()
