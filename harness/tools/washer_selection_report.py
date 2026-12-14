"""Verify the complete trace from certified baseline to de-duplicated strict intake."""

from pathlib import Path
from collections import Counter
import json
from proxy_variants import frozen, check, DAY, read, ROOT
from hashlib import sha256


def checksum(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def audit():
    p = DAY / "20261214_0648_humano_replay"
    v = DAY / "20261214_0649_replay_v22_check"
    f = DAY / "20261214_0645_humano_replay"
    admitted = read(ROOT / "training.json")
    contact = read(ROOT / "contact_quality.json")
    motion = read(ROOT / "motion_audit.json")
    decisions = admitted["variant_selection"]
    check(
        motion["training_sha"] == checksum(ROOT / "training.json")
        and all(checksum(ROOT / k) == h for k, h in contact["signatures"].items()),
        "stale audits",
    )
    check(
        decisions["implementation"] == checksum(ROOT / "tools/choose_variants.py"), "choice drift"
    )
    validation = frozen(v)
    rows = []
    for name, status in frozen(p)["cases"].items():
        case = p / "cases" / name
        meta = read(case / "profile.json")
        trial = case / status["selected"]
        prior = Path(meta["source_trial"])
        before = read(prior / "replay.json")
        proof = read(trial / "replay.json")
        actual = read(trial / "result.json")
        (a,) = [r for r in admitted["train"] if r["source_sha256"] == meta["raw_sha"]]
        (dup,) = [r for r in admitted["excluded"] if r["integration"] == before["integration_sha"]]
        sig = proof["integration_sha"]
        check(
            a["path"] == str(trial) and a["integration"] == sig and dup["reason"] == "duplicate",
            trial,
        )
        check(
            proof["exact"]
            and proof["certified"]
            and all(proof["matched"].values())
            and proof["matched"]["washer_fidelity"]
            and not proof["washer_fidelity"]["flags"]
            and actual["washer_fidelity"] == proof["washer_fidelity"],
            trial,
        )
        check(
            any(
                x["integration"] == sig and x["match"] and x["accepted"]
                for x in validation["results"]
            ),
            v,
        )
        check(
            any(r["integration"] == sig and r["keep"] and not r["proxy"] for r in contact["rows"]),
            name,
        )
        offsets = []
        for d in (prior, trial):
            offsets.append(read(d / "plan.json")["offset"])
        a0, b0 = [read(d.parent / "try00/result.json") for d in (prior, trial)]
        check(a0["initial_sha"] == b0["initial_sha"], "reset mismatch")
        attempts = [read(t) for t in sorted(case.glob("try*/result.json"))]
        check(
            len(attempts) == status["attempts"]
            and len({(x["hand_sha"], x["token_sha"]) for x in attempts}) == 1
            and all(x["copied"] == x["mixed"] == x["same_float32_bytes"] == 0 for x in attempts),
            case,
        )
        side = ["left", "right"][meta["refined_side"]]
        rows.append(
            dict(
                source=name,
                previous=str(prior),
                chosen=str(trial),
                sha=meta["raw_sha"],
                integration=sig,
                old_new_xy_m=offsets,
                old_new_direct_pass=[a0["physical"], b0["physical"]],
                old_new_direct_angle=[a0["min_tail"], b0["min_tail"]],
                side=side,
                old_new_hand_p95=[
                    r["metrics"]["hand_rad"][side]["p95"]
                    for r in (meta["prior_fidelity"], proof["washer_fidelity"])
                ],
                door=a["door"],
                grip_N=proof["metrics"]["grip_peak"],
                attempts=len(attempts),
                frames=a["frames"],
            )
        )
    fail = []
    for name, status in frozen(f)["cases"].items():
        trials = [read(t) for t in sorted((f / "cases" / name).glob("try*/result.json"))]
        check(
            len(trials) == status["attempts"]
            and status["selected"] is None
            and all(x["status"] == "complete" for x in trials),
            name,
        )
        fail.append(
            dict(
                source=name,
                attempts=len(trials),
                physical=sum(x["physical"] for x in trials),
                quality=sum(x["quality"] for x in trials),
                rejects_if_physical=Counter(
                    k
                    for x in trials
                    if x["physical"]
                    for k in x["flags"] + x["faucet_fidelity"]["flags"]
                ),
            )
        )
    (video,) = read(p / "comparison_video_sources.json")
    check(
        checksum(video["shallow"]) == checksum(video["path"]) == video["sha256"]
        and any(
            video["right"] == r["chosen"] and int(video["nb_read_frames"]) == r["frames"]
            for r in rows
        ),
        "video",
    )
    return dict(
        washer=rows,
        faucet=fail,
        video=video,
        timings={r.name: read(r / "timing.json") for r in (f, p, v)},
    )


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
