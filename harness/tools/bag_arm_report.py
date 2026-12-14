"""Verify all source-clock left-arm sweeps against the frozen parent. No simulation."""

from proxy_variants import ROOT, DAY, check, frozen, read
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(ROOT))
from bag_refine import BASE, TRIAL, model, plan, fidelity, sha, digest
from tools.precision import flags


def metrics(p, measured=None):
    a = read(p / "result.json")
    check(
        a["status"] == "complete"
        and a["steps"] == 4 * a["frames"]
        and a["copied"] == a["mixed"] == a["same_float32_bytes"] == 0,
        p,
    )
    g = a["grip_review"]
    d = measured or a["bag_fidelity"]
    m = d["metrics"]
    check(d["flags"] == flags(m, True), p)
    return dict(
        trial=p.name,
        offset=read(p / "plan.json")["offset"],
        initial=a["initial_sha"],
        tape=a["token_sha"],
        hand=a["hand_sha"],
        motion_flags=d["flags"],
        left_arm_p95_rad=m["arm_rad"]["left"]["p95"],
        left_wrist_p95_m=m["wrist_m"]["left"]["p95"],
        flags=a["flags"],
        task=a["physical"],
        quality=a["quality"],
        accepted=a["accepted"],
        held=a["held_frames"],
        over_bin=g["opposed_over_bin_before_open"],
        last_opposed=g["last_opposed"],
        tilt=g["tilt"]["max_tilt_deg"],
        geometry=g["geometry"],
        peak_N=a["metrics"]["grip_peak"],
        end_displacement_m=a.get("bin_error_end"),
        steps=a["steps"],
    )


def summary():
    check(frozen(BASE.parents[1])["cases"][BASE.name]["selected"] == TRIAL.name, BASE)
    m = model(BASE)
    with np.load(TRIAL / "frames.npz") as z, np.load(BASE / "reference.npz") as ref:
        check(digest(z["qpos"]) == read(TRIAL / "replay.json")["trace_sha"], TRIAL)
        parent = metrics(TRIAL, fidelity(m, ref, z["qpos"]))
    cases = {}
    for id in ("0803", "0805", "0807"):
        root = DAY / f"20261214_{id}_humano_replay"
        check(
            read(root / "experiment.json")["purpose"]["baseline_paths"] == [str(BASE.parents[1])],
            root,
        )
        for name, r in frozen(root)["cases"].items():
            c = root / "cases" / name
            row = read(c / "profile.json")
            check(
                row["proxy"]
                and row["release_review_required"]
                and r == read(c / "done.json")
                and all(sha(c / f) == sha(BASE / f) for f in ("scene.xml", "reference.npz")),
                c,
            )
            spec = row["treatment"]
            deposit = spec.get("deposit_only", False)
            with np.load(BASE / "input.npz") as b, np.load(c / "input.npz") as z:
                check(
                    np.array_equal(plan(m, b["body"], row, spec["value"], deposit), z["body"])
                    and all(np.array_equal(b[k], z[k]) for k in ("initial", "hands")),
                    c,
                )
            trials = [metrics(p.parent) for p in sorted(c.glob("try*/result.json"))]
            check(
                len({a["tape"] for a in trials}) == 1
                and all(a["hand"] == parent["hand"] for a in trials)
                and len(trials) == r["attempts"],
                c,
            )
            matching = [a for a in trials if a["initial"] == parent["initial"]]
            check(bool(matching) == deposit, c)
            if r["selected"]:
                t = c / r["selected"]
                proof = read(t / "replay.json")
                check(proof["certified"] and proof["exact"] and all(proof["matched"].values()), t)
            cases[name] = dict(
                id=root.name,
                timing=read(root / "timing.json"),
                selected=r["selected"],
                gain=spec["value"],
                deposit_only=deposit,
                paired=matching[0]["trial"] if matching else None,
                task=sum(a["task"] for a in trials),
                quality=sum(a["quality"] for a in trials),
                trials=trials,
            )
    return dict(parent=parent, cases=cases)


if __name__ == "__main__":
    data = summary()
    (ROOT / "bag_arm.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name, case in data["cases"].items():
        v = next(t for t in case["trials"] if t["trial"] == (case["paired"] or "try00"))
        print(
            name,
            case["selected"],
            case["task"],
            case["quality"],
            v["trial"],
            *[v[k] for k in ("left_arm_p95_rad", "left_wrist_p95_m", "held", "over_bin", "flags")],
            v["geometry"]["drift_m"],
            v["geometry"]["frozen_wall_m"],
        )
