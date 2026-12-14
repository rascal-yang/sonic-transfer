"""Read-only audit of the paired and held-out wrist motion and finger correction batches."""

from pathlib import Path
import csv, json
from grail_summary import video, verify
from report import read, here, root


def summarize():
    day = root / "experiments/2026-12/14"
    motion = read(here / "motion_audit.json")
    strict = {r["integration"] for r in motion["train"] if not r["flags"]}
    train = {r["integration"] for r in read(here / "training.json")["train"]}
    verify(train == {r["integration"] for r in motion["train"]}, "rebuild precision")
    records = []
    timing = {}
    for stamp in ("0515", "0520", "0524", "0528"):
        p = day / f"20261214_{stamp}_humano_replay"
        audit = read(p / "execution_audit.json")
        verify(audit["passed"], p)
        timing[p.name] = read(p / "timing.json")
        if stamp == "0520":
            entry = video(p, read(p / "comparison_video_sources.json")[0])
            timing[p.name]["comparison"] = entry
        cert = set()
        for case, status in audit["cases"].items():
            c = p / "cases" / case
            meta = read(c / "profile.json")
            files = sorted(c.glob("try*/result.json"))
            verify(
                len(files) == status["attempts"] and status["reason"] in ("certified", "exhausted"),
                c,
            )
            first = read(files[0])
            for f in files:
                r = read(f)
                verify(
                    r["status"] == "complete"
                    and r["token_sha"] == first["token_sha"]
                    and r["hand_sha"] == meta["hand_sha"]
                    and r["copied"] == r["mixed"] == 0,
                    f,
                )
                picked = f.parent.name == status["selected"]
                key = r["integration_sha"]
                if picked:
                    proof = read(f.parent / "replay.json")
                    verify(
                        r["accepted"]
                        and proof["certified"]
                        and all(proof["matched"].values())
                        and key == proof["integration_sha"],
                        f,
                    )
                    cert.add(key)
                row = dict(
                    experiment=p.name,
                    episode=meta["episode"],
                    trial=f.parent.name,
                    steps=r["steps"],
                    physical=r["physical"],
                    quality=r["quality"],
                    certified=picked,
                    selected=picked and key in train,
                    precision=picked and key in strict,
                    angle=r["end"],
                    lever_ticks=r["lever"]["lever_ticks"],
                    flags=",".join(r["flags"]),
                )
                if "faucet_fidelity" in r:
                    scores = r["faucet_fidelity"]
                    row["local_flags"] = ",".join(scores["flags"])
                    for k, v in scores["metrics"].items():
                        if isinstance(v, dict) and "right" in v:
                            row[k + "_right_p95"] = v["right"]["p95"]
                records.append(row)
        if cert:
            v = read(root / f"exports/flywheel_v22_{p.name[:13]}/verification.json")
            check = Path(v["experiment"])
            verify(
                read(check / "execution_audit.json")["passed"]
                and cert == {x["integration"] for x in v["results"]}
                and len(v["results"]) == len(cert),
                check,
            )
            timing[check.name] = read(check / "timing.json")
        rows = [r for r in records if r["experiment"] == p.name]
        print(
            p.name,
            len(rows),
            *(
                sum(r[k] for r in rows)
                for k in ("steps", "physical", "quality", "certified", "selected", "precision")
            ),
        )
    with (here / "faucet_center_trials.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)
    (here / "faucet_center_timing.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    summarize()
