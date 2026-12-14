"""Derive a short shoulder retraction from repeated pre-grasp table strikes."""

from pathlib import Path
import numpy as np
from clearance import profile
from carton_transfer import transfer, match_transfer, PUBLICATION
from sonic_transfer.common import BODY, read, require, sha
from sonic_transfer.source import model
from tools.carton_recovery import contact


def detect(logs):
    require(
        len(logs) == 14 and all(a["status"] == "complete" for a in logs), "incomplete H01 sweep"
    )
    hits = []
    for i, a in enumerate(logs[1:], 1):
        if contact(a) != "approach/dining_table/hand":
            continue
        impact = a["peak_impacts"]["external"]
        link, _, _ = max(impact["pairs"], key=lambda p: p[2])
        hits.append((i, link.split("_")[0], impact["tick"], a["first_touch"]))
    if len(hits) < 10 or len(set(h[1] for h in hits)) != 1:
        return None
    side = hits[0][1]
    require(side in ("left", "right"), "hand side")
    ticks = [h[2] for h in hits]
    start, end = min(ticks), max(ticks)
    if start - 60 < 65 or end + 63 >= min(h[3] for h in hits):
        return None
    return dict(
        side=side,
        peaks=ticks,
        indices=[h[0] for h in hits],
        ramp=[start - 60, start - 15, end + 18, end + 63],
    )


def seed(ep):
    from carton_support import source, exhausted
    from tools.continue_carton import audited

    p = source(ep)
    exhausted(p)
    require(audited(p)["carton_transfer"], "requires direct transfer")
    data = [read(p / f"try{i:02}/result.json") for i in range(14)]
    signal = detect(data)
    require(signal is not None, "no repeatable unilateral table impact before contact")
    return p, signal


def correct(m, b, h, trace, amount):
    from adapters import landmarks

    require(amount in (10, 14, 18), "shoulder pitch magnitude")
    side = trace["side"]
    j = BODY.index(side + "_shoulder_pitch_joint") + 7
    t, u, v, w = trace["ramp"]
    n = len(b)
    out = b.copy()
    out[:, j] += amount * 0.01 * profile(n, [(0, 0), (t, 0), (u, 1), (v, 1), (w, 0), (n - 1, 0)])
    lo, hi = m.joint(BODY[j - 7]).range
    require(
        lo <= out[:, j].min() <= out[:, j].max() <= hi and np.array_equal(b[w:], out[w:]),
        "invalid approach",
    )
    idx = sorted(set(trace["peaks"]))

    def hand(x):
        return landmarks(m, x[idx], h[idx])[:, int(side == "right"), :, 0]

    shift = hand(out) - hand(b)
    require(shift.min() > 0, "predicted movement towards table")
    return out, dict(min_dx_m=float(shift.min()), max_dx_m=float(shift.max()))


def build(out, ep, amount):
    p, trace = seed(ep)
    r, q, b, h = transfer(out, ep)
    require(trace["ramp"][-1] < r["offline_ik"]["last_low"] - 58, "overlap grasp")
    b, shift = correct(model(out), b, h, trace, amount)
    r.update(
        approach_table=trace,
        approach_amount=amount,
        approach_fk=shift,
        approach_parent=str(p),
        prediction="Retract the affected arm from the dining table before grasping to reduce approach impact. Check remaining lift, support, tilt and motion gates independently.",
    )
    r["reference"] += (
        f" Add {amount * 0.01} rad to {trace['side']} shoulder pitch with smooth ramp {trace['ramp']} before grasp."
    )
    return r, q, b, h


def pressure(ep):
    from carton_support import source, evidence

    p = source(ep)
    event = evidence(ep)
    start = read(p / "profile.json")["offline_ik"]["last_low"]
    return p, dict(side=event["side"], anchor=event["parent_index"], ramp=[start, start + 45])


def relief(m, b, h, trace, cm):
    from clearance import vertical

    require(cm in (2, 4), "wrist relief")
    side = trace["side"]
    start, end = trace["ramp"]
    knots = {k: [(0, 0), (len(b) - 1, 0)] for k in ("left", "right")}
    knots[side] = [(0, 0), (start, 0), (end, cm * 0.01), (len(b) - 1, cm * 0.01)]
    result, stats = vertical(m, b, knots, direction=np.array([0.0, -1 if side == "left" else 1, 0]))
    cols = 22 if side == "left" else 29
    err = stats[side]["peak_errors_m_rad_and_delta_rad"]
    require(
        np.all(err < np.array([0.007, 0.017, 0.20]))
        and np.array_equal(b[: start + 1], result[: start + 1])
        and np.array_equal(b[:, :cols], result[:, :cols])
        and np.array_equal(b[:, cols + 7 :], result[:, cols + 7 :]),
        "relief IK",
    )
    return result, dict(peak_m_rad_delta=err.tolist())


def widen(out, ep, cm):
    p, trace = pressure(ep)
    r, q, b, h = transfer(out, ep)
    b, stats = relief(model(out), b, h, trace, cm)
    r.update(
        wrist_relief=trace,
        relief_cm=cm,
        relief_ik=stats,
        relief_parent=str(p),
        prediction="During lift, move the wrist on the side with elbow support laterally out, checking hand contact, extra support and carton tilt.",
    )
    r["reference"] += (
        f" During lift move {trace['side']} wrist {cm} cm outward with orientation target unchanged, smooth ramp {trace['ramp']} then held."
    )
    return r, q, b, h


def check(folder, record, files):
    from tools.carton_recovery import assess

    rows = record["cases"]
    widen_arm = "wrist_relief" in rows[0]
    if widen_arm:
        parent_key, trace_key, amount_key, audit_key = (
            "relief_parent",
            "wrist_relief",
            "relief_cm",
            "relief_ik",
        )
        load, adapt = pressure, relief
    else:
        parent_key, trace_key, amount_key, audit_key = (
            "approach_parent",
            "approach_table",
            "approach_amount",
            "approach_fk",
        )
        load, adapt = seed, correct
    require(
        all(r.get(trace_key) for r in rows)
        and (widen_arm or len({r[amount_key] for r in rows}) == 1),
        "approach cohort",
    )
    match_transfer(folder, record, files)
    record["metrics"]["carton_publication"] = PUBLICATION
    base = Path(rows[0][parent_key]).parents[1]
    old = read(base / "experiment.json")
    hashes = read(base / "hashes.json")
    require(
        all(old[k] == record[k] for k in ("budget", "metrics", "control"))
        and old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "approach settings",
    )
    files.extend(
        base / k
        for k in (
            "experiment.json",
            "contract.sha256",
            "hashes.json",
            "physics.json",
            "execution_audit.json",
            "selection.json",
        )
    )
    for r in rows:
        p, signal = load(r["episode"])
        c = folder / "cases" / r["name"]
        prior = read(p / "profile.json")
        require(
            assess(p, routing=False)["selected"] is None
            and p.parents[1] == base
            and signal == r[trace_key]
            and str(p) == r[parent_key]
            and all(
                r[k] == prior[k]
                for k in (
                    "initial_sha",
                    "hand_sha",
                    "raw_sha",
                    "ticks",
                    "prefix",
                    "tail",
                    "revision",
                    "carton_yaw",
                    "inward_cm",
                )
            )
            and read(base / "physics.json")[p.name] == read(folder / "physics.json")[r["name"]],
            "unmatched approach",
        )
        for k in ("input.npz", "scene.xml", "reference.npz", "profile.json"):
            require(sha(p / k) == hashes[str(p / k)], "approach parent drift")
            files.append(p / k)
        require(sha(c / "scene.xml") == sha(p / "scene.xml"), "carton scene")
        for key in ("reference.npz", "input.npz"):
            with np.load(p / key) as z, np.load(c / key) as current:
                expected = dict(z)
                if key == "input.npz":
                    expected["body"], audit = adapt(
                        model(p), expected["body"], expected["hands"], signal, r[amount_key]
                    )
                    require(audit == r[audit_key], "approach prediction")
                require(
                    z.files == current.files
                    and all(np.array_equal(current[k], expected[k]) for k in z),
                    "reference difference",
                )
        files.extend(
            [
                p / "placement.json",
                p / "done.json",
                *p.glob("try*/result.json"),
                *p.glob("try*/plan.json"),
            ]
        )
    if widen_arm:
        record["purpose"].update(
            baseline_paths=[str(base)],
            hypothesis=rows[0]["prediction"],
            planned_changes=[
                "Only outward wrist IK amplitude on affected side from last_low to last_low+45 then held. Each paired with its own ranked H01 transfer. Preserve orientation target, opposite arm, base, hands, timing, gates and measured G schedule. No source latent."
            ],
        )
        record["control"]["stage_interfaces"][0]["target_source"] += (
            " Unilateral lateral wrist relief IK during lift."
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "carton_approach.relief after carton_transfer.transfer. No prompt."
        )
        return
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            f"Only pre-contact shoulder pitch +{rows[0]['approach_amount'] * 0.01} rad on the affected side during approach_table.ramp. Paired by episode with original ranked H01. Same scene, initial state, hands, grasp, timing, gates and 13 measured G offsets. Re-encode independently, no source latent."
        ],
    )
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Short unilateral shoulder retraction before grasp."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "carton_approach.correct after carton_transfer.transfer. No prompt."
    )
