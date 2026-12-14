"""Recheck each hand-only intervention, the v2.2 proof and strict admission. No stepping."""

import json
from pathlib import Path
from proxy_variants import ROOT, DAY, frozen, read, check
from precision import features, reference, model, digest, sha
import numpy as np
from grail_tension import commands


def motion(p):
    case = p.parent
    r = read(case / "profile.json")
    _, q, h = reference(
        case, r, {Path(k): v for k, v in read(case.parents[1] / "hashes.json").items()}
    )
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    check(digest(x) == read(p / "replay.json")["trace_sha"], p)
    error = features(model(case), q, h, x[65 : 65 + len(q)])["wrist_m"][:, 1]
    k = r["closure"]
    return dict(
        peak_tick=int(error.argmax() + 65),
        max_m=float(error.max()),
        p95_m=float(np.percentile(error, 95)),
        above_8cm_ticks=(np.flatnonzero(error > 0.08) + 65).tolist(),
        max_after_closure_m=float(error[k:].max()),
    )


def summary():
    strict = read(ROOT / "strict.json")
    for f, h in strict["signatures"].items():
        check(sha(ROOT / f) == h, f)
    admitted = {v["integration"] for v in strict["train"]}
    train = read(ROOT / "training.json")
    rows = {v["integration"]: v for v in train["train"] + train["excluded"]}
    runs = {}
    for num in ("0750", "0752", "0753", "0754"):
        root = DAY / f"20261214_{num}_humano_replay"
        meta = read(root / "experiment.json")
        run = dict(timing=read(root / "timing.json"), cases={})
        runs[root.name] = run
        for name, done in frozen(root)["cases"].items():
            c = root / "cases" / name
            r = read(c / "profile.json")
            base = Path(r["tension_parent"])
            check(
                done == read(c / "done.json")
                and meta["purpose"]["baseline_paths"] == [str(base.parents[1])],
                c,
            )
            frozen(base.parents[1])
            with np.load(base / "input.npz") as old, np.load(c / "input.npz") as new:
                check(
                    all(np.array_equal(old[k], new[k]) for k in ("initial", "body"))
                    and np.array_equal(commands(old["hands"], r), new["hands"]),
                    c,
                )
            prior = np.array(read(base / "placement.json")["offsets"])
            xy = np.array(read(c / "placement.json")["offsets"])
            delta = np.linalg.norm(xy - prior, axis=1)
            trials = []
            tokens = set()
            run["cases"][name] = dict(
                parent=str(base), max_offset_drift_m=float(delta.max()), trials=trials
            )
            for i, f in enumerate(sorted(c.glob("try*/result.json"))):
                a = read(f)
                check(
                    a["status"] == "complete"
                    and a["steps"] == 4 * a["frames"]
                    and a["copied"] == a["mixed"] == 0
                    and r["hand_sha"] == a["hand_sha"]
                    and np.array_equal(xy[i], read(f.parent / "plan.json")["offset"]),
                    f,
                )
                tokens.add(a["token_sha"])
                t = {
                    k: a.get(k)
                    for k in (
                        "held_frames",
                        "final_opposed",
                        "steps",
                        "quality",
                        "physical",
                        "accepted",
                        "flags",
                        "end",
                    )
                }
                t.update(
                    attempt=f.parent.name,
                    grip_N=a["metrics"]["grip_peak"],
                    offset_m=xy[i].tolist(),
                    offset_change_m=float(delta[i]),
                    max_dz_m=a.get("height_error_m", {}).get("maximum"),
                    max_axis_rad=a.get("axis_error_rad", {}).get("maximum"),
                )
                if f.parent.name == done["selected"]:
                    proof = read(f.parent / "replay.json")
                    key = a["integration_sha"]
                    v = rows[key]
                    check(
                        proof["certified"]
                        and proof["exact"]
                        and all(proof["matched"].values())
                        and proof["integration_sha"] == key
                        and v["path"] == str(f.parent),
                        f,
                    )
                    verify = Path(v["verification"])
                    check(
                        any(
                            x["integration"] == key
                            and x["match"]
                            and x["accepted"]
                            and x["frames"] == a["frames"]
                            for x in frozen(verify)["results"]
                        ),
                        verify,
                    )
                    t.update(
                        verification=verify.name,
                        verification_timing=read(verify / "timing.json"),
                        wrist=motion(f.parent),
                        strict=key in admitted,
                        geometry=v["bottle"],
                        integration=key,
                    )
                trials.append(t)
            check(
                len(tokens) == 1
                and len(trials) == done["attempts"]
                and sum("verification" in t for t in trials) == int(bool(done["selected"])),
                c,
            )
        run["videos"] = []
        for f in root.glob("comparison_video_sources*.json"):
            for rec in read(f):
                check(
                    sha(rec["path"]) == sha(rec["shallow"]) == rec["sha256"]
                    and Path(rec["shallow"]).parent == root
                    and read(Path(rec["right"]) / "replay.json")["trace_sha"] == rec["trace"],
                    f,
                )
                run["videos"].append(rec)
    return runs


if __name__ == "__main__":
    data = summary()
    (ROOT / "grail_closure.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    for name, run in data.items():
        for case, info in run["cases"].items():
            trials = info["trials"]
            print(
                name,
                case,
                len(trials),
                [(t["strict"], t["wrist"]) for t in trials if "verification" in t],
            )
