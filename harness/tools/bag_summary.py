"""Summarize frozen bag runs by treatment, not as independent demonstrations."""

from report import root, collect, read


def summarize():
    all_cases = {
        x["case"]: x["experiment"]
        for x in collect()
        if x["case"].startswith("bag_")
        and not read(root / x["evidence"] / "profile.json").get("events")
    }
    print(
        "| 批次 | 版本 | 试位数 | 最早触碰帧 | 对指抬升 ≥15 帧 | 搬运 ≥10 帧 | 到桶上方 | 最长对指抬升帧 | 对应末次对指帧 | 该次峰值 N | 认证数 |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case, exp in all_cases.items():
        p = next((root / "experiments").glob("????-??/??/" + exp)) / "cases" / case
        ds = {f.parent.name: read(f) for f in p.glob("try*/result.json")}
        assert all(d["status"] == "complete" and d["steps"] == 6864 for d in ds.values())
        assert len({(d["token_sha"], d["hand_sha"]) for d in ds.values()}) == 1
        key = max(sorted(ds), key=lambda k: ds[k].get("held_frames", 0))
        best = ds[key]

        def count(name, threshold):
            return sum((d.get(name) or 0) >= threshold for d in ds.values())

        held = best["held_frames"]
        proof = read(p / "done.json")["selected"]
        print(
            "|",
            " | ".join(
                map(
                    str,
                    [
                        exp,
                        case,
                        len(ds),
                        min(
                            (d["first_touch"] for d in ds.values() if d["first_touch"] >= 0),
                            default="–",
                        ),
                        count("held_frames", 15),
                        count("carried", 10),
                        count("above_bin", 1),
                        f"{held} ({key})" if held else "0",
                        best["grip_review"].get("last_opposed", "未记录") if held else "–",
                        round(best["metrics"]["grip_peak"], 2) if held else "–",
                        int(bool(proof)),
                    ],
                )
            ),
            "|",
        )
    print()
    for exp in sorted(set(all_cases.values())):
        p = next((root / "experiments").glob("????-??/??/" + exp))
        t = read(p / "timing.json")
        print(
            "|",
            " | ".join(
                map(
                    str,
                    [
                        f"[{exp}](../../{p.relative_to(root)}/)",
                        t["start"],
                        t["end"],
                        *[
                            round(t[k], 3)
                            for k in [
                                "planning_freeze_s",
                                "simulation_and_review_s",
                                "rendering_s",
                                "total_s",
                            ]
                        ],
                    ],
                )
            ),
            "|",
        )


if __name__ == "__main__":
    summarize()
