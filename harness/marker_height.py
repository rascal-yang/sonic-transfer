"""O03 single-factor recovery. Use archived failed measurements, never original latent."""

import json
import numpy as np
from marker_transfer import gentle, gentle_seed, validate_seed, AXIAL
from clearance import vertical
from sonic_transfer.source import model
from sonic_transfer.common import read, sha, require, digest

DAY = gentle_seed.parents[2]


def parent(ep):
    paths = [
        p
        for p in DAY.glob(f"*_humano_replay*/cases/dojo_O03-{ep}-gentle")
        if (p.parents[1] / "execution_audit.json").exists()
    ]
    require(len(paths) == 1, "expected one audited gentle parent")
    return paths[0]


def height(p):
    a = read(p / "try00/result.json")
    cue = read(p / "profile.json")["closure"]
    x = np.asarray(a["sampled_hand_centers_5hz_m"])[:, 1, 2]
    t = np.arange(len(x)) * 10 - cue
    return float(np.median(np.interp([-5, 0, 5, 10], t, x)))


def target(p, kind, gain):
    require(gain in (50, 75, 100, 125, 150), "gain")
    k = 65 + read(p / "profile.json")["closure"]
    a = read(p / "try00/result.json")
    require(
        a["status"] == "complete" and not read(p / "done.json")["selected"],
        "requires failed complete parent",
    )
    ref = height(gentle_seed)
    actual = height(p)
    if kind == "depth":
        require(
            actual - ref > 0.004 and a["metrics"]["external_peak"] <= 10,
            "requires high closure without excess table impact",
        )
        shift = max(-0.035, (ref - actual) * gain / 100)
        ticks = [k - 44, k - 8, k + 17, k + 51]
    else:
        peak = a["peak_impacts"]["external"]
        i = peak["tick"]
        require(
            kind == "approach"
            and peak["N"] > 10
            and 93 < i < k - 28
            and peak["pairs"]
            and all(b.startswith("right_hand_") and obj == "O01" for b, obj, _ in peak["pairs"]),
            "early desk impact",
        )
        shift = 0.012 * gain / 100
        ticks = [i - 28, i - 4, i + 6, i + 27]
    return dict(
        kind=kind,
        gain=gain,
        shift_m=shift,
        ticks=ticks,
        prior_center_z_m=actual,
        seed_center_z_m=ref,
    )


def adjust(m, b, plan):
    lo, s, e, hi = plan["ticks"]
    z = plan["shift_m"]
    n = len(b) - 1
    path = dict(left=[(0, 0), (n, 0)], right=[(0, 0), (lo, 0), (s, z), (e, z), (hi, 0), (n, 0)])
    new, diag = vertical(m, b, path, direction=np.array([0.0, 0.0, 1.0]))
    require(
        np.array_equal(b[: lo + 1], new[: lo + 1])
        and np.array_equal(b[hi:], new[hi:])
        and np.array_equal(b[:, :29], new[:, :29]),
        "right arm only",
    )
    require(diag["right"]["peak_errors_m_rad_and_delta_rad"][0] < 0.005, "IK residual")
    return new, diag


def build(out, ep, kind, gain):
    p = parent(ep)
    plan = target(p, kind, gain)
    r, q, b, h = gentle(out, ep)
    b, diag = adjust(model(out), b, plan)
    r.update(
        marker_height=plan,
        height_ik=diag,
        prediction="Improve closure depth or reduce early desk impact while retaining the source movement, latch and physical lift.",
    )
    r["reference"] += (
        f" Offline right wrist vertical pulse from {p.name} measurements. Offset {plan['shift_m']} m at {plan['ticks']}, no change to finger targets."
    )
    return r, q, b, h


def check(folder, record, files):
    rows = record["cases"]
    require(all("marker_height" in r for r in rows), "mixed experiment")
    factors = {(r["marker_height"]["kind"], r["marker_height"]["gain"]) for r in rows}
    bases = {parent(r["episode"]).parents[1] for r in rows}
    require(len(factors) == len(bases) == 1, "one factor and baseline")
    root = bases.pop()
    kind, gain = factors.pop()
    files.extend(validate_seed(gentle_seed))
    files.append(gentle_seed / "try00/result.json")
    for k, v in read(root / "contract.sha256").items():
        require(sha(root / k) == v, "baseline drift")
    old = read(root / "experiment.json")
    a = read(root / "execution_audit.json")
    pins = read(root / "hashes.json")
    files.extend(
        root / k
        for k in (
            "experiment.json",
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
            "physics.json",
        )
    )
    require(
        a["passed"]
        and pins[str(root / "physics.json")] == sha(root / "physics.json")
        and old["runtime"] == record["runtime"]
        and old["budget"] == record["budget"]
        and old["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and old["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda v: v.tolist())),
        "baseline settings",
    )
    for r in rows:
        p = parent(r["episode"])
        c = folder / "cases" / r["name"]
        for f in [p / k for k in ("scene.xml", "reference.npz", "input.npz", "profile.json")]:
            require(sha(f) == pins[str(f)], "baseline asset drift")
            files.append(f)
        done = read(p / "done.json")
        trials = sorted(p.glob("try*/result.json"))
        files.extend(trials + [p / "done.json", p / "placement.json"])
        prev = read(p / "profile.json")
        require(
            a["cases"][p.name] == done
            and done["attempts"] == len(trials)
            and read(p / "placement.json")["parent"] == read(trials[0])["trace_sha"],
            "parent trial",
        )
        require(
            all(
                v == read(c / "profile.json")[k]
                for k, v in prev.items()
                if k not in ("body_sha", "reference", "name", "planning_s", "prediction")
            )
            and sha(p / "scene.xml") == sha(c / "scene.xml")
            and sha(p / "reference.npz") == sha(c / "reference.npz")
            and read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name],
            "unmatched inputs",
        )
        plan = target(p, kind, gain)
        with np.load(p / "input.npz") as z:
            expected, _ = adjust(model(c), z["body"], plan)
            require(
                r["marker_height"] == plan
                and digest(expected) == r["body_sha"] != prev["body_sha"],
                "vertical pulse",
            )
    record["control"] = old["control"]
    record["metrics"] = old["metrics"]
    record["purpose"].update(
        baseline_paths=[str(root)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            f"Only right wrist offline Z reference via seven-joint IK, {kind} at {gain}% gain. Depth uses measured right index/middle mean link Z at cue -5,0,5,10 from interpolated 5Hz failed and certified O03-7 direct rollouts, median gap capped at 35 mm. Approach uses a 12 mm pulse around early desk peak before closure. Per-case marker_height records actual single pulse. Fixed initial state, commands to fingers, motion and task gates. Re-encode and recompute measured G then same offsets {AXIAL} cm. No source latent."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "marker_height.target and adjust, clearance.vertical, marker_transfer.gentle. No prompt."
    )
