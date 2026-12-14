"""Fixed O03 method transferred to other episodes. No access to the source motion tokens."""

import json
import tempfile
from pathlib import Path
import numpy as np
from sonic_transfer.common import ROOT, read, require, sha, digest
from tools.lift_ik import AXIAL

baseline = ROOT / "experiments/2026-12/14/20261214_0046_humano_replay"
baseline_seed = baseline / "cases/dojo_O03-2-rise7-hold55-axial"


def build(out, episode):
    from adapters import early_lift

    require(episode >= 0 and episode != 2, "use distinct source")
    row, q, body, h = early_lift(out, episode, 7, 55, True)
    row.update(
        marker_transfer=True,
        prediction="Contact-aligned +Y stencil and fixed closure-relative right wrist rise and latch should retain the pen at the end on new O03 sources. Check terminal support, hand contacts and motion fidelity.",
    )
    return row, q, body, h


def offsets(delta):
    return (np.asarray(delta) + 0.01 * np.array(AXIAL)).tolist()


gentle_seed = ROOT / "experiments/2026-12/14/20261214_0106_humano_replay/cases/dojo_O03-7-soft30"


def gentle(out, episode):
    require(episode >= 8, "hold out earlier marker examples")
    row, q, b, h = soft_grasp(out, episode, 30)
    row["gentle_transfer"] = True
    return row, q, b, h


def validate_seed(seed=baseline_seed):
    baseline = seed.parents[1]
    soft = seed == gentle_seed
    selected = "try00" if soft else "try01"
    from adapters import early_lift

    for file, h in read(baseline / "contract.sha256").items():
        require(sha(baseline / file) == h, "seed contract")
    hashes = read(baseline / "hashes.json")
    frozen = [
        baseline / "physics.json",
        *[seed / name for name in ("profile.json", "scene.xml", "input.npz", "reference.npz")],
    ]
    for p in frozen:
        require(sha(p) == hashes[str(p)], "seed drift")
    a = read(baseline / "execution_audit.json")
    cert = read(seed / selected / "replay.json")
    require(
        a["passed"]
        and a["cases"][seed.name]["selected"] == selected
        and cert["certified"]
        and all(cert["matched"].values()),
        "baseline certificate",
    )
    prev = read(seed / "profile.json")
    with tempfile.TemporaryDirectory() as temp:
        _, q, b, h = (
            soft_grasp(Path(temp), 7, 30) if soft else early_lift(Path(temp), 2, 7, 55, True)
        )
        require(
            all(
                digest(x) == prev[k + "_sha"] for k, x in (("initial", q), ("body", b), ("hand", h))
            ),
            "seed reconstruction",
        )
    stencil = seed / "placement.json"
    if soft:
        # soft30 succeeded directly. Compare stencil against its failed sibling in same contract.
        stencil = baseline / "cases/dojo_O03-7-soft70/placement.json"
        require(
            read(stencil)["parent"] == read(stencil.parent / "try00/result.json")["trace_sha"],
            "stencil",
        )
    historical = np.array(read(stencil)["offsets"][1:])
    require(
        historical.shape == (13, 2)
        and np.allclose(historical, offsets(historical[0] - [0, 0.03]), atol=1e-14, rtol=0),
        "seed placements",
    )
    return (
        frozen
        + [
            baseline / k
            for k in ("contract.sha256", "experiment.json", "hashes.json", "execution_audit.json")
        ]
        + [seed / selected / "replay.json", stencil]
    )


def check(folder, record, files):
    rows = record["cases"]
    if any("impact_tick" in r for r in rows):
        return check_clearance(folder, record, files)
    soft = any(r.get("gentle_transfer") for r in rows)
    require(all(bool(r.get("gentle_transfer")) == soft for r in rows), "paired cohort")
    if not soft and any("clearance_mm" in r or "soften_pct" in r for r in rows):
        return check_clearance(folder, record, files)
    seed = gentle_seed if soft else baseline_seed
    baseline = seed.parents[1]
    files.extend(validate_seed(seed))
    base = read(baseline / "experiment.json")
    prior = read(seed / "profile.json")
    physics = read(folder / "physics.json")
    require(
        len({r["raw_sha"] for r in rows}) == len(rows)
        and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["budget"] == record["budget"]
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and base["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and base["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:],
        "transfer setup",
    )
    for r in rows:
        cur = folder / "cases" / r["name"]
        require(
            r.get("marker_transfer")
            and r["episode"] != prior["episode"]
            and r.get("soften_pct") == prior.get("soften_pct")
            and r["raw_sha"] != prior["raw_sha"]
            and all(
                prior[k] == r[k]
                for k in (
                    "source",
                    "task",
                    "instruction",
                    "code",
                    "target",
                    "runtime_task",
                    "revision",
                    "initial_sha",
                    "prefix",
                    "tail",
                    "lift_recovery",
                    "rise_cm",
                    "hold_delay",
                    "axial",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and sha(cur / "scene.xml") == sha(seed / "scene.xml")
            and physics[cur.name] == read(baseline / "physics.json")[seed.name],
            "transfer episode",
        )
        # Confirm derived commands and source fidelity reference from scratch before launch.
        with tempfile.TemporaryDirectory() as temp:
            meta, q, b, h = (gentle if soft else build)(Path(temp), r["episode"])
            require(
                meta["closure"] == r["closure"]
                and str(meta["raw"]) == r["raw"]
                and digest(q) == r["initial_sha"]
                and digest(b) == r["body_sha"]
                and digest(h) == r["hand_sha"],
                "transfer reconstruction",
            )
            with (
                np.load(Path(temp) / "reference.npz") as ref,
                np.load(cur / "reference.npz") as actual,
            ):
                require(all(np.array_equal(ref[k], actual[k]) for k in ref), "unmodified source")
    record["control"] = base["control"]
    record["metrics"] = base["metrics"]
    record["purpose"].update(
        hypothesis=f"Test the fixed {seed.name} certified trajectory retargeting method on different source demonstrations. No policy learning or exact source layout assumption.",
        baseline_paths=[str(baseline)],
        planned_changes=[
            f"Change only source episode and its dependent duration, reference, fingers and measured projection. Same H50 right hand with {prior.get('soften_pct', 0)}% early attenuation, cue+55 hold and 7cm right wrist IK. First direct, then up to 13 marker XY sites in cm from measured center {AXIAL}, as in {baseline.name}. No demonstrations are spliced. No other search or mode change."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "marker_transfer.py, adapters.py, dojo_lift.py, tools/lift_ik.py and clearance.py. No prompt."
    )


transfer_base = ROOT / "experiments/2026-12/14/20261214_0057_humano_replay"


def avoid_desk(m, body, closure, mm):
    from clearance import vertical

    require(mm in (3, 6, 9, 12, 15, 18, 21, 24, 27, 30), "invalid clearance")
    k = closure + 65
    end = len(body) - 1
    knots = {
        "left": [(0, 0), (end, 0)],
        "right": [
            (0, 0),
            (k - 28, 0),
            (k - 4, mm * 0.001),
            (k + 6, mm * 0.001),
            (k + 27, 0),
            (end, 0),
        ],
    }
    out, audit = vertical(m, body, knots, direction=np.array([0.0, 0.0, 1.0]))
    require(
        np.array_equal(out[: k - 27], body[: k - 27])
        and np.array_equal(out[k + 27 :], body[k + 27 :])
        and np.array_equal(out[:, :29], body[:, :29]),
        "clearance scope",
    )
    return out, audit


def raised(out, episode, amount):
    from sonic_transfer.source import model

    row, q, b, h = build(out, episode)
    b, diag = avoid_desk(model(out), b, row["closure"], amount)
    row.update(
        clearance_mm=amount,
        clearance_ik=diag,
        prediction="Reduce pre-contact thumb and finger table impact below 10 N without losing opposed grip, final lift or fidelity. Excess clearance may miss the pen.",
    )
    row["reference"] += (
        f" Offline right-wrist Z correction {amount} mm peak at cue-4 to cue+6, zero at cue-28 and cue+27. No finger change."
    )
    return row, q, b, h


def check_clearance(folder, record, files):
    from sonic_transfer.source import model

    impact = any("impact_tick" in r for r in record["cases"])
    require(all(("impact_tick" in r) == impact for r in record["cases"]), "impact cohort")
    softer = not impact and any("soften_pct" in r for r in record["cases"])
    require(
        all(
            ("soften_pct" in r) == (softer or impact) and ("clearance_mm" in r) != softer
            for r in record["cases"]
        ),
        "separate factors",
    )
    src = heldout if impact else transfer_base
    for name, h in read(src / "contract.sha256").items():
        require(sha(src / name) == h, "baseline drift")
    hashes = read(src / "hashes.json")
    base = read(src / "experiment.json")
    files.extend(
        src / k
        for k in (
            "experiment.json",
            "execution_audit.json",
            "contract.sha256",
            "hashes.json",
            "physics.json",
        )
    )
    require(
        read(src / "execution_audit.json")["passed"]
        and sha(src / "physics.json") == hashes[str(src / "physics.json")]
        and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["budget"] == record["budget"]
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and base["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and base["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:],
        "marker setup",
    )
    for row in record["cases"]:
        cur = folder / "cases" / row["name"]
        prev = src / "cases" / f"dojo_O03-{row['episode']}-{'gentle' if impact else 'transfer'}"
        for name in ("scene.xml", "input.npz", "reference.npz", "profile.json"):
            require(sha(prev / name) == hashes[str(prev / name)], "clearance anchor")
            files.append(prev / name)
        old = read(prev / "profile.json")
        require(
            (row.get("soften_pct") if softer else row.get("clearance_mm"))
            and all(
                row[k] == old[k]
                for k in (
                    "source",
                    "task",
                    "code",
                    "episode",
                    "revision",
                    "raw_sha",
                    "ticks",
                    "initial_sha",
                    "body_sha" if softer else "hand_sha",
                    "closure",
                    "lift_recovery",
                    "hold_delay",
                    "rise_cm",
                    "prefix",
                    "tail",
                    "marker_transfer",
                    "axial",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and sha(prev / "scene.xml") == sha(cur / "scene.xml")
            and read(src / "physics.json")[prev.name] == read(folder / "physics.json")[cur.name],
            "marker match",
        )
        with (
            np.load(prev / "input.npz") as z,
            np.load(prev / "reference.npz") as ref,
            np.load(cur / "reference.npz") as actual,
        ):
            if softer:
                expected = soften(z["hands"], row["closure"], row["soften_pct"])
                changed = "hand_sha"
            else:
                center = row["closure"]
                if impact:
                    tick = measured_desk_impact(prev)
                    require(
                        row["impact_tick"] == tick
                        and old["soften_pct"] == row["soften_pct"] == 30
                        and row["gentle_transfer"],
                        "incorrect peak",
                    )
                    center = tick - 65
                expected, _ = avoid_desk(model(cur), z["body"], center, row["clearance_mm"])
                changed = "body_sha"
            require(
                digest(expected) == row[changed] != old[changed]
                and all(np.array_equal(ref[k], actual[k]) for k in ref),
                "paired input",
            )
        trials = sorted(prev.glob("try*/result.json"))
        files.extend(trials)
        require(
            any(
                read(p)["flags"] == ["external_peak"]
                and any(pair[1] == "O01" for pair in read(p)["peak_impacts"]["external"]["pairs"])
                for p in trials
            ),
            "no evidence of desk impact",
        )
    record["control"] = base["control"]
    record["metrics"] = base["metrics"]
    record["purpose"].update(
        hypothesis="A short vertical adjustment at approach can reduce table impact and preserve marker lift in retargeted Dojo grasps.",
        baseline_paths=[str(src)],
        planned_changes=[
            f"Only vary peak of right wrist Z correction via offline IK at closure cue -28/-4/+6/+27 ticks. Before and after identical body reference. H50 hand and latch, 7 cm lift, G stencil in cm {AXIAL}, timing, scene, robot, quality and acceptance fixed, regenerate SONIC tokens and marker XY offsets from the new full execution."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "marker_transfer.py, clearance.py, adapters.py, dojo_lift.py and tools/lift_ik.py. No prompt."
    )

    if impact:
        record["purpose"].update(
            hypothesis="Can measured pregrasp collision time guide a localized wrist Z adjustment to preserve physical marker pickup with a lower table impact?",
            planned_changes=[
                f"Against 0110 same episode, change only peak amplitude of a smooth right wrist Z correction at observed table peak -28/-4/+6/+27 ticks. No effect on body reference outside this interval. Fixed hand, including 30% early attenuation, closure, 7cm lift and latch. Same G sites {AXIAL} cm from new measured projection, same physics, acceptance, reset and budget. No contact-based real-time feedback."
            ],
        )
    if softer:
        record["purpose"].update(
            hypothesis="Less abrupt initial finger closure can avoid digit impacts with the desk while keeping the later demonstrated grasp.",
            planned_changes=[
                f"Against 0057 only right finger target attenuation toward pre-closure, with smooth envelope -10 to +25 around original cue, plateau -2 to +8. Keep lift body byte-identical, no extra clearance. Same reference, closure and latch timing, G offsets {AXIAL} cm centered on each measured projection. Same physics, thresholds, starting state, controls and budgets."
            ],
        )


def soften(cmd, closure, pct):
    from clearance import profile

    require(pct in (30, 50, 70, 90), "finger amplitude")
    k = 65 + closure
    gain = pct / 100.0
    u = profile(
        len(cmd),
        [(0, 0), (k - 10, 0), (k - 2, gain), (k + 8, gain), (k + 25, 0), (len(cmd) - 1, 0)],
    )
    out = cmd.copy()
    sl = slice(k - 9, k + 25)
    out[sl, 7:] = cmd[sl, 7:] + u[sl, None] * (cmd[k - 10, 7:] - cmd[sl, 7:])
    return out


def soft_grasp(out, episode, pct):
    row, q, b, h = build(out, episode)
    row.update(
        soften_pct=pct,
        prediction="Reduce the cue+5 table force while recovering the same closure targets by cue+25. Too much delay may allow rolling.",
    )
    row["reference"] += (
        f" Early right-hand closure attenuated by {pct}% toward pre-closure. Exact hand targets restored from cue+25."
    )
    return row, q, b, soften(h, row["closure"], pct)


heldout = ROOT / "experiments/2026-12/14/20261214_0110_humano_replay"


def measured_desk_impact(case):
    prior = read(case / "profile.json")
    direct = read(case / "try00/result.json")
    peak = direct["peak_impacts"]["external"]
    trials = [read(p) for p in sorted(case.glob("try*/result.json"))]
    require(
        not read(case / "done.json")["selected"]
        and any(
            a["physical"]
            and a["flags"] == ["external_peak"]
            and a["peak_impacts"]["external"] == peak
            for a in trials
        )
        and direct["flags"] == ["external_peak"]
        and peak["pairs"]
        and all(b.startswith("right_hand_") and o == "O01" for b, o, n in peak["pairs"])
        and 65 + 28 < peak["tick"] < prior["closure"] + 65 - 28,
        "requires isolated early desk collision and prior task pass",
    )
    return peak["tick"]


def impact_avoid(out, episode, amount):
    from sonic_transfer.source import model

    prev = heldout / "cases" / f"dojo_O03-{episode}-gentle"
    tick = measured_desk_impact(prev)
    row, q, b, h = gentle(out, episode)
    b, diagnostic = avoid_desk(model(out), b, tick - 65, amount)
    row.update(
        impact_tick=tick,
        clearance_mm=amount,
        clearance_ik=diagnostic,
        prediction="Reduce the isolated desk impact at the measured peak and recover the identical reach and grasp references before finger closure.",
    )
    row["reference"] += (
        f" Offline right wrist Z pulse {amount} mm at observed impact tick {tick}, support [-28,+27]."
    )
    return row, q, b, h
