"""Rebuild the two fixed held-out cohort reports from audited evidence, without simulation."""

from collections import Counter
import json
from pathlib import Path
from dojo_results import summarize, check, sha, read, here, root
from grail_summary import video

BATCHES = {
    "simple_faucet_ranked": ("20261214_0417_humano_replay", 12),
    "grail_ranked": ("20261214_0425_humano_replay", 16),
}


def evidence(name, exp, count):
    path = here / "manifests" / (name + ".json")
    p = root / "experiments/2026-12/14" / exp
    rows = [r for r in summarize(path) if r.get("experiment") == exp]
    check(len(rows) == count and sorted(v["rank"] for v in rows) == list(range(1, count + 1)), exp)
    for f, h in read(p / "contract.sha256").items():
        check(sha(p / f) == h, f)
    videos = [
        video(p, v) for f in sorted(p.glob("*video_sources*.json")) for v in read(f)
    ]
    trials = [read(f) for r in rows for f in sorted(Path(r["evidence"]).glob("try*/result.json"))]
    full = [v for v in trials if v["status"] == "complete"]
    check(
        len(trials) == sum(r["trials"] for r in rows)
        and len(full) == sum(r["complete"] for r in rows),
        exp,
    )
    train = {
        e["path"]: e for e in read(here / "training.json")["train"] if e["experiment_id"] == exp
    }
    proofs = {}
    admitted = []
    for r in rows:
        if not r["in_training"]:
            continue
        trial = Path(r["evidence"]) / r["selected"]
        e = train[str(trial)]
        rr = read(trial / "replay.json")
        check(
            rr["certified"]
            and all(rr["matched"].values())
            and rr["integration_sha"] == e["integration"],
            trial,
        )
        proof = Path(e["verification"])
        proofs[proof.name] = read(proof / "timing.json")
        admitted.append(
            dict(
                selector=r["selector"],
                trial=str(trial),
                export=str(proof),
                frames=e["frames"],
                metrics=rr["metrics"],
                deformation=rr["deformation"],
                review=e[e["task"]],
            )
        )
    check(len(admitted) == len(train), exp)
    return dict(
        experiment=exp,
        manifest_sha=sha(path),
        timing=read(p / "timing.json"),
        verification=proofs,
        videos=videos,
        attempts=len(trials),
        complete=len(full),
        attempt_passes={
            k: sum(int(v[k]) for v in full) for k in ("physical", "quality", "accepted")
        },
        failed_flags=Counter(k for v in full for k in v["flags"]),
        physical_rejection_flags=Counter(
            k for v in full if v["physical"] and not v["quality"] for k in v["flags"]
        ),
        sources=len(rows),
        source_passes={
            k: sum(bool(r[k]) for r in rows)
            for k in ("task_pass", "quality_pass", "joint_pass", "certified", "in_training")
        },
        frames=sum(e["frames"] for e in admitted),
        admitted=admitted,
    )


if __name__ == "__main__":
    out = [evidence(n, *args) for n, args in BATCHES.items()]
    (here / "ranked_evidence.json").write_text(
        json.dumps(out, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
