"""Per-condition transport evidence from audited attempts. Includes incomplete falls separately."""

import json, csv, hashlib
from pathlib import Path

here = Path(__file__).resolve().parents[1]
read = lambda f: json.loads(f.read_text())


def collect():
    for p in sorted((here.parents[1] / "experiments").glob("????-??/??/*_humano_replay*")):
        if not (p / "execution_audit.json").exists():
            continue
        cases = list(p.glob("cases/hiw_8-11-*"))
        if not cases:
            continue
        audit = read(p / "execution_audit.json")
        assert audit["passed"]
        for k, h in read(p / "contract.sha256").items():
            assert hashlib.sha256((p / k).read_bytes()).hexdigest() == h
        for case in sorted(cases):
            a = read(case / "done.json")
            r = read(case / "profile.json")
            assert a == audit["cases"][case.name] and r["proxy"]
            trials = [(u.parent.name, read(u)) for u in sorted(case.glob("try*/result.json"))]
            assert len(trials) == a["attempts"]
            complete = [(n, t) for n, t in trials if t["status"] == "complete"]
            for n, t in complete:
                assert (
                    t["token_sha"] == trials[0][1]["token_sha"] and t["hand_sha"] == r["hand_sha"]
                )

            def lifted(t):
                return t["first_touch"] >= 65 and t["held_frames"] >= 15

            def retained(t):
                e = t["grip_review"]["events"]
                event = next(a for a in e if a["tick"] == r["release"] + 65 - 60)
                return lifted(t) and event["digit_N"][0] > 0.1 and max(event["digit_N"][1:]) > 0.1

            choice = max(
                complete,
                key=lambda item: (
                    retained(item[1]),
                    lifted(item[1]),
                    item[1]["held_frames"],
                    item[1]["max_lift"],
                ),
                default=None,
            )
            diagnostics = dict.fromkeys(
                (
                    "diagnostic",
                    "lift_m",
                    "opposed_lift_frames",
                    "release_tick_xy_error_m",
                    "joint_p95",
                    "path_p95",
                    "external_peak_N",
                    "evidence",
                )
            )
            if choice is not None:
                key, d = choice
                target = next(
                    e for e in d["grip_review"]["events"] if e["tick"] == r["release"] + 65
                )
                delta = sum((a - b) ** 2 for a, b in zip(target["object"], r["bin_xy"])) ** 0.5
                diagnostics.update(
                    diagnostic=key,
                    lift_m=round(d["max_lift"], 4),
                    opposed_lift_frames=d["held_frames"],
                    release_tick_xy_error_m=round(delta, 4),
                    joint_p95=round(d["deformation"]["joints_rad"]["p95"], 4),
                    path_p95=round(d["deformation"]["path_m"]["p95"], 4),
                    external_peak_N=round(d["metrics"]["external_peak"], 2),
                    evidence=str(case / key / "result.json"),
                )
            yield dict(
                experiment=p.name,
                case=case.name,
                total=len(trials),
                complete=len(complete),
                falls=sum(t["status"] == "fall_or_floor" for _, t in trials),
                pickup=sum(lifted(t) for _, t in complete),
                opposition_before_release=sum(retained(t) for _, t in complete),
                moved_under_contact=sum(
                    lifted(t) and t.get("carried", 0) >= 10 for _, t in complete
                ),
                over_opening=sum(lifted(t) and t.get("above_bin", 0) > 0 for _, t in complete),
                task=sum(t["physical"] for _, t in trials),
                quality=sum(t["quality"] for _, t in trials),
                certified=bool(a["selected"]),
                **diagnostics,
            )


if __name__ == "__main__":
    rows = list(collect())
    with (here / "hiw_cases.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*list(r.values())[1:-1])
