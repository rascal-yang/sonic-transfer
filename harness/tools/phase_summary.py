"""Report admitted and accidental outcomes separately, never turn a partial trace into a pass."""

from report import collect, read
from pathlib import Path


def controlled(a):
    return a["physical"] and a["grip_review"]["opposed_over_bin_before_open"] == 20


def summarize():
    print(
        "| 批次 | 变体 | 源编号 | 执行 | 抬升 | 搬运 | 物理通过 | 且按时夹持 | 质量通过 | 认证 | 自碰峰值 N | 原位关节 P95 rad |"
    )
    print("|---|---|" + "---:|" * 10)
    experiments = []
    for record in collect():
        p = Path(record["evidence"])
        if not p.name.startswith("bag_"):
            continue
        row = read(p / "profile.json")
        if "events" not in row:
            continue
        ds = [read(f) for f in sorted(p.glob("try*/result.json"))]
        if not all(a["status"] == "complete" and a["steps"] == 4 * row["ticks"] for a in ds):
            raise ValueError("incomplete attempt " + str(p))
        assert len({(a["hand_sha"], a["token_sha"]) for a in ds}) == 1
        assert all(a["same_float32_bytes"] == a["copied"] == a["mixed"] == 0 for a in ds)
        direct = ds[0]
        print(
            "|",
            " | ".join(
                map(
                    str,
                    [
                        record["experiment"],
                        p.name,
                        row["episode"],
                        len(ds),
                        sum(d["held_frames"] >= 15 for d in ds),
                        sum((d.get("carried") or 0) >= 10 for d in ds),
                        sum(d["physical"] for d in ds),
                        sum(controlled(d) for d in ds),
                        sum(d["quality"] for d in ds),
                        int(record["certified"]),
                        round(max(a["metrics"]["self_peak"] for a in ds), 2),
                        round(direct["deformation"]["joints_rad"]["p95"], 4),
                    ],
                )
            ),
            "|",
        )
        experiments.append(p.parents[1])
    print()
    for e in sorted(set(experiments)):
        t = read(e / "timing.json")
        print(
            "|",
            " | ".join(
                map(
                    str,
                    [
                        f"[{e.name}](../../experiments/{e.parents[1].name}/{e.parent.name}/{e.name}/)",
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
