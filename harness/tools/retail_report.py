"""Reconcile planned sites, actual attempts, admission and repeat evidence."""

import json, csv
from pathlib import Path
from collections import Counter
from report import read, here, root
from grail_summary import verify, video
from dojo_results import sha


def main():
    rows = []
    timings = {}
    training = read(here / "training.json")["train"]
    eligible = {r["integration"] for r in training}
    strict = {r["integration"] for r in read(here / "motion_audit.json")["train"] if not r["flags"]}
    for p in sorted((root / "experiments").glob("????-??/??/*_humano_replay*")):
        if not (p / "execution_audit.json").exists():
            continue
        audit = read(p / "execution_audit.json")
        keys = [k for k in audit["cases"] if k.startswith("dojo_R02-")]
        if not keys:
            continue
        verify(audit["passed"], p)
        for k, h in read(p / "contract.sha256").items():
            verify(sha(p / k) == h, p)
        timings[p.name] = read(p / "timing.json")
        if (p / "comparison_video_sources.json").exists():
            timings[p.name]["videos"] = [
                video(p, e) for e in read(p / "comparison_video_sources.json")
            ]
        proof = set()
        for key in keys:
            c = p / "cases" / key
            info = read(c / "profile.json")
            done = read(c / "done.json")
            verify(done == audit["cases"][key] and sha(Path(info["raw"])) == info["raw_sha"], c)
            direct = read(c / "try00/result.json")
            plan = read(c / "placement.json") if (c / "placement.json").exists() else None
            if plan:
                verify(plan["parent"] == direct["trace_sha"], c)
            count = 0
            for i, d in enumerate(sorted(c.glob("try*"))):
                pos = read(d / "plan.json")["offset"]
                if plan:
                    verify(pos == plan["offsets"][i], d)
                row = dict(
                    experiment=p.name,
                    source=info["episode"],
                    case=key,
                    attempt=d.name,
                    x=pos[0],
                    y=pos[1],
                )
                rows.append(row)
                if (d / "invalid.json").exists():
                    row["status"] = "invalid"
                    continue
                count += 1
                a = read(d / "result.json")
                row.update(
                    status=a["status"],
                    steps=a["steps"],
                    physical=a["physical"],
                    quality=a["quality"],
                    certified=d.name == done["selected"],
                    copied=a["copied"],
                    mixed=a["mixed"],
                    same=a["same_float32_bytes"],
                )
                if a["status"] != "complete":
                    continue
                verify(
                    a["token_sha"] == direct["token_sha"]
                    and a["hand_sha"] == info["hand_sha"]
                    and a["copied"] == a["mixed"] == 0,
                    d,
                )
                b = a["basket"]
                ext = a["peak_impacts"].get("external", {})
                row.update(
                    peak_clearance=b["peak_clearance"],
                    tail_clearance=b["tail_clearance"],
                    stable=b["stable_tail"],
                    physical_flags=" ".join(b["errors"]),
                    flags=" ".join(a["flags"]),
                    grip_N=a["metrics"]["grip_peak"],
                    external_N=a["metrics"]["external_peak"],
                    impact=str(ext.get("pairs", [])),
                    relative_tick=b.get("load", {}).get("from_closure"),
                    peak_tilt_deg=a.get("basket_review", {}).get("whole_deg"),
                    hold_tilt_deg=a.get("basket_review", {}).get("hold_deg"),
                    publication_veto=" ".join(a.get("basket_review", {}).get("warnings", []))
                    if "basket_review" in a
                    else "not measured online",
                    wrist_p95_m=a["basket_fidelity"]["metrics"]["wrist_m"]["right"]["p95"],
                    hand_p95_rad=a["basket_fidelity"]["metrics"]["hand_rad"]["right"]["p95"],
                )
                if row["certified"]:
                    cert = read(d / "replay.json")
                    verify(
                        cert["certified"]
                        and all(cert["matched"].values())
                        and cert["basket"] == b
                        and cert["basket_fidelity"] == a["basket_fidelity"]
                        and a["accepted"],
                        d,
                    )
                    proof.add(a["integration_sha"])
                    row.update(
                        train=a["integration_sha"] in eligible,
                        strict=a["integration_sha"] in strict,
                    )
            verify(count == done["attempts"], c)
        if proof:
            v = read(root / f"exports/flywheel_v22_{p.name[:13]}/verification.json")
            check = Path(v["experiment"])
            verify(
                read(check / "execution_audit.json")["passed"]
                and proof == {x["integration"] for x in v["results"]},
                check,
            )
            timings[check.name] = read(check / "timing.json")
        group = [r for r in rows if r["experiment"] == p.name]
        print(
            p.name,
            len(keys),
            dict(Counter(r["status"] for r in group)),
            *(
                sum(r.get(k, 0) for r in group)
                for k in ("steps", "physical", "quality", "certified", "strict")
            ),
        )
    print(len({r["source"] for r in rows}), "unique", len(rows), "plans")
    with (here / "retail_trials.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    (here / "retail_timing.json").write_text(
        json.dumps(timings, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
