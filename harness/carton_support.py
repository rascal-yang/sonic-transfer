"""Extend one exhausted H01 placement search from persistent unilateral elbow contacts."""

import os, json
from pathlib import Path
from carton_transfer import PUBLICATION
import numpy as np
from carton_transfer import transfer, match_transfer, transferred_sites
from sonic_transfer.common import ROOT, read, sha, require


def archive(key, historical):
    """Use the supplied batch lineage as a unit, never mix it with historical defaults."""
    if "H01_PARENTS" not in os.environ:
        return ROOT / "experiments/2026-12/14" / ("20261214_" + historical + "_humano_replay")
    specified = json.loads(os.environ["H01_PARENTS"])
    if key not in specified:
        return None
    p = Path(specified[key]).resolve(strict=True)
    require(
        p.is_relative_to(ROOT / "experiments") and (p / "execution_audit.json").is_file(),
        "missing audited H01 " + key,
    )
    return p


def exhausted(path):
    done = read(path / "done.json")
    require(
        not done["selected"] and done["reason"] == "exhausted" and done["attempts"] == 14,
        "requires an exhausted 14-trial parent: " + path.name,
    )


BASE = archive("transfer", "0320")


def source(ep):
    require(BASE is not None, "missing transfer parent")
    return BASE / "cases" / f"dojo_H01-{ep}-transfer"


def stencil(offsets, trials):
    """From the lowest-impact upright bilateral near miss move away from the affected arm."""
    require(len(offsets) == len(trials) == 14, "incomplete sweep")
    anchors = []
    for k, a in enumerate(trials):
        support = a.get("carton_support", {})
        if (
            a["accepted"]
            and not a["carton_review"]["warnings"]
            and support.get("warnings") == ["terminal_carton_support"]
            and support["bilateral_ticks"] == 50
            and support["other_ticks"] == 50
        ):
            for side, sign in (("left", -1), ("right", 1)):
                if support["links"].get(side + "_elbow_link") == 50:
                    anchors.append((a["metrics"]["external_peak"], k, sign))
    require(anchors and len(set(v[2] for v in anchors)) == 1, "no unique affected elbow")
    _, k, sign = min(anchors)
    # Facing world -X. Positive X steps back, signed Y moves that elbow away from the box.
    known = np.array(offsets)
    sites = []
    for dy in (1, 2, 3, 4):
        for dx in (0, 1, -1, 2, -2, 3, -3):
            xy = known[k] + 0.01 * np.array([dx, sign * dy])
            if np.linalg.norm(known - xy, axis=1).min() < 1e-6:
                continue
            sites.append(xy.tolist())
            if len(sites) == 13:
                return dict(parent_index=k, side="left" if sign < 0 else "right", offsets=sites)
    raise ValueError("insufficient new sites")


def evidence(ep):
    path = source(ep)
    exhausted(path)
    prev = read(path / "placement.json")["offsets"]
    logs = [read(path / f"try{i:02}/result.json") for i in range(14)]
    return stencil(prev, logs)


def build(out, ep):
    row, q, b, h = transfer(out, ep)
    row.update(
        support_search=evidence(ep),
        prediction="Step laterally towards the elbow in persistent contact, varying fore-aft distance at fixed commands. Aim for bilateral terminal support without arm assistance, tilt or over-force.",
    )
    return row, q, b, h


def arm_reference(m, body, row, side, phase):
    from carton_elbow import adjust

    require(phase in ("early", "late") and side in ("left", "right"), "arm correction")
    t = row["offline_ik"]["last_low"]
    result, log = adjust(m, body, t - (83 if phase == "early" else 0), 4)
    arm = slice(22, 29) if side == "left" else slice(29, 36)
    out = body.copy()
    out[:, arm] = result[:, arm]
    meta = log[side]
    require(
        meta["min_tail_shift_m"] > 0.009
        and meta["peak_m_rad_m_rad_m"][0] < 0.011
        and meta["peak_m_rad_m_rad_m"][1] < 0.05,
        "elbow correction residual",
    )
    return out, meta


def unilateral(out, ep, phase):
    from sonic_transfer.source import model

    row, q, b, h = transfer(out, ep)
    side = evidence(ep)["side"]
    body, log = arm_reference(model(out), b, row, side, phase)
    row.update(
        arm_phase=phase,
        affected_side=side,
        arm_plan=log,
        prediction="Limit sustained elbow support by moving the affected elbow out while retaining the original wrist pose target. Compare pre-lift vs post-lift onset, monitor hand contacts, posture and impact.",
    )
    row["reference"] += (
        f" {side} elbow out 4 cm nominal, ramp {log['ramp']} then hold. Wrist target unchanged. Record actual residuals."
    )
    return row, q, body, h


def check(folder, record, files):
    from sonic_transfer.source import model

    arm = "arm_phase" in record["cases"][0]
    require(all(("arm_phase" in r) == arm for r in record["cases"]), "mixed support intervention")
    match_transfer(folder, record, files)
    record["metrics"]["carton_publication"] = PUBLICATION
    for k, v in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == v, "archive contract")
    old = read(BASE / "experiment.json")
    hashes = read(BASE / "hashes.json")
    audit = read(BASE / "execution_audit.json")
    record["carton_parents"] = {"transfer": str(BASE)}
    files.extend(
        BASE / k
        for k in (
            "contract.sha256",
            "hashes.json",
            "experiment.json",
            "physics.json",
            "execution_audit.json",
            "selection.json",
        )
    )
    require(
        audit["passed"]
        and all(old[k] == record[k] for k in ("budget", "control", "metrics"))
        and old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "support baseline settings",
    )
    for row in record["cases"]:
        p = source(row["episode"])
        cur = folder / "cases" / row["name"]
        done = read(p / "done.json")
        prior = read(p / "profile.json")
        require(
            done == audit["cases"][p.name]
            and done["attempts"] == 14
            and not done["selected"]
            and (
                row["affected_side"] == evidence(row["episode"])["side"]
                if arm
                else row["support_search"] == evidence(row["episode"])
            ),
            "base not exhausted",
        )
        for path in (
            BASE / "physics.json",
            BASE / "selection.json",
            *[p / k for k in ("profile.json", "reference.npz", "scene.xml", "input.npz")],
        ):
            require(sha(path) == hashes[str(path)], "prior input drift")
            files.append(path)
        require(
            all(
                prior[k] == row[k]
                for k in (
                    "raw_sha",
                    "initial_sha",
                    "hand_sha",
                    "ticks",
                    "revision",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                    "carton_yaw",
                    "inward_cm",
                )
            )
            and (arm or prior["body_sha"] == row["body_sha"])
            and read(BASE / "physics.json")[p.name] == read(folder / "physics.json")[cur.name]
            and sha(p / "scene.xml") == sha(cur / "scene.xml"),
            "support source drift",
        )
        for f in ("input.npz", "reference.npz"):
            with np.load(p / f) as a, np.load(cur / f) as b:
                expected = dict(a)
                if arm and f == "input.npz":
                    expected["body"], info = arm_reference(
                        model(cur), a["body"], prior, row["affected_side"], row["arm_phase"]
                    )
                    require(info["ramp"] == row["arm_plan"]["ramp"], "elbow timing")
                require(
                    a.files == b.files and all(np.array_equal(expected[k], b[k]) for k in a),
                    "support reference drift",
                )
        files.extend([p / "done.json", p / "placement.json"])
        offsets = read(p / "placement.json")["offsets"]
        first = read(p / "try00/result.json")
        for i, xy in enumerate(offsets):
            trial = p / f"try{i:02}"
            r = read(trial / "result.json")
            require(
                read(trial / "plan.json")["offset"] == xy
                and r["status"] == "complete"
                and r["token_sha"] == first["token_sha"]
                and r["hand_sha"] == row["hand_sha"],
                "prior trial",
            )
            files.extend([trial / "result.json", trial / "plan.json"])
    if arm:
        record["purpose"].update(
            baseline_paths=[str(BASE)],
            hypothesis=record["cases"][0]["prediction"],
            planned_changes=[
                "Single factor, onset of secondary IK moving the affected elbow outward. Historical control unchanged (no correction), early last_low-58..-3, late last_low+25..+80. Both use a 4 cm soft target. Opposite arm, wrist targets, source, hand commands, original 13-site G rule, physics and thresholds fixed. Recompute measured G independently per tape."
            ],
        )
        record["control"]["stage_interfaces"][0]["target_source"] += (
            " Secondary unilateral elbow-out IK over per-case arm_plan ramp."
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "carton_support.arm_reference and carton_elbow.adjust. No prompt."
        )
        return
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Continuation of the same failed source. Verify reconstructed original execution before additional robot XY sites relative to lowest impact bilateral near miss with sustained elbow contact. Unchanged hands, body, timing, criteria and simulator. Extra placement budget, no algorithm comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "carton_support.stencil after carton_transfer, no prompt"
    )


def additional(row, direct, center):
    p = source(row["episode"])
    orig = read(p / "try00/result.json")
    require(
        all(
            orig[k] == direct[k]
            for k in (
                "initial_sha",
                "token_sha",
                "hand_sha",
                "motor_sha",
                "trace_sha",
                "velocity_sha",
                "integration_sha",
                "force_sha",
                "steps",
                "deformation",
                "flags",
            )
        ),
        "direct drift",
    )
    require(
        transferred_sites(center) == read(p / "placement.json")["offsets"][1:]
        and row["support_search"] == evidence(row["episode"]),
        "support placement drift",
    )
    return row["support_search"]["offsets"]


PHASE_BASE = archive("arm", "0329")


def phase_path(ep, phase):
    require(PHASE_BASE is not None, "missing arm parent")
    return PHASE_BASE / "cases" / f"dojo_H01-{ep}-arm{phase}"


def slope(p):
    exhausted(p)
    xy = np.array(read(p / "placement.json")["offsets"])
    logs = [read(p / f"try{i:02}/result.json") for i in range(len(xy))]
    good = [
        i
        for i, r in enumerate(logs)
        if r["accepted"]
        and not r["carton_support"]["warnings"]
        and r["carton_review"]["warnings"] == ["carton_tilt"]
    ]
    require(good, "no bilateral tilt anchor")
    k = min(good, key=lambda i: logs[i]["carton_review"]["peak_deg"])
    side = read(p / "profile.json")["affected_side"]
    sign = -1 if side == "left" else 1
    # Keep the box nearer to the torso for less tilt, step laterally away from wrist contact.
    sites = []
    for dx, dy in [
        (-1, 1),
        (0, 1),
        (-1, 2),
        (0, 2),
        (-1, 3),
        (0, 3),
        (-2, 1),
        (-2, 2),
        (-2, 3),
        (-1, 4),
        (0, 4),
        (-2, 4),
        (-3, 1),
        (-3, 2),
        (-3, 3),
        (-3, 4),
        (1, 1),
        (1, 2),
        (1, 3),
    ]:
        x = xy[k] + 0.01 * np.array([dx, sign * dy])
        if np.linalg.norm(xy - x, axis=1).min() < 1e-6:
            continue
        sites.append(x.tolist())
        if len(sites) == 13:
            return dict(index=k, origin=xy[k].tolist(), sites=sites)
    raise ValueError("insufficient tilt sites")


def tilt(out, ep, phase):
    row, q, b, h = unilateral(out, ep, phase)
    row.update(
        tilt_search=slope(phase_path(ep, phase)),
        prediction="Extend the G grid around the bilateral hold closest to upright, to reduce tilt and avoid wrist impacts. Reject extra support.",
    )
    return row, q, b, h


def check_tilt(folder, record, files):
    check(folder, record, files)
    record["carton_parents"]["arm"] = str(PHASE_BASE)
    verify_parent(folder, record, files, PHASE_BASE, phase_path, "tilt_search", slope)
    if any("fine_search" in r for r in record["cases"]):
        record["carton_parents"]["tilt"] = str(TILT_BASE)
        verify_parent(folder, record, files, TILT_BASE, tilt_path, "fine_search", bracket)


def verify_parent(folder, record, files, base, parent, search_key, planner):
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "phase parent drift")
    hashes = read(base / "hashes.json")
    old = read(base / "experiment.json")
    audit = read(base / "execution_audit.json")
    files.extend(
        base / k
        for k in (
            "contract.sha256",
            "hashes.json",
            "experiment.json",
            "execution_audit.json",
            "physics.json",
        )
    )
    require(
        audit["passed"]
        and all(record[k] == old[k] for k in ("budget", "control", "metrics"))
        and old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "phase setup",
    )
    for r in record["cases"]:
        p = parent(r["episode"], r["arm_phase"])
        c = folder / "cases" / r["name"]
        prior = read(p / "profile.json")
        for path in [
            base / "physics.json",
            *[p / k for k in ("input.npz", "reference.npz", "scene.xml", "profile.json")],
        ]:
            require(sha(path) == hashes[str(path)], "phase inputs")
            files.append(path)
        require(
            all(
                prior[k] == r[k]
                for k in (
                    "raw_sha",
                    "body_sha",
                    "initial_sha",
                    "hand_sha",
                    "ticks",
                    "affected_side",
                    "arm_phase",
                )
            )
            and read(base / "physics.json")[p.name] == read(folder / "physics.json")[c.name]
            and sha(c / "scene.xml") == sha(p / "scene.xml")
            and r[search_key] == planner(p),
            "phase reference",
        )
        done = read(p / "done.json")
        require(
            done == audit["cases"][p.name] and done["attempts"] == 14 and not done["selected"],
            "incomplete parent",
        )
        files.extend([p / "placement.json", p / "done.json"])
        for i, v in enumerate(read(p / "placement.json")["offsets"]):
            t = p / f"try{i:02}"
            a = read(t / "result.json")
            require(
                read(t / "plan.json")["offset"] == v
                and a["token_sha"] == read(p / "try00/result.json")["token_sha"]
                and a["hand_sha"] == r["hand_sha"]
                and a["status"] == "complete",
                "parent placement",
            )
            files.extend([t / "plan.json", t / "result.json"])
    if search_key == "fine_search":
        record["purpose"].update(
            baseline_paths=[str(base)],
            hypothesis=record["cases"][0]["prediction"],
            planned_changes=[
                "Continue only the exhausted 0331 variant with verified unchanged motion. Refine XY between an upright but arm-supported lift and a tilted bilateral lift, spacing below 1cm. Same acceptance and posture gates. Additional trial budget. No increased coverage claimed for sub-centimeter offsets."
            ],
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "carton_support.bracket on frozen H01 pairs, no prompt"
        )
        return
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Per arm continuation only. Reconstruct and match direct motion. Only robot XY reset changes relative to its 0329 arm. Extend G grid adjacent to least tilted hand-only near miss. Extra placement budget. No between-arm efficacy inference."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "carton_support.slope from frozen bilateral near misses, no prompt"
    )


def next_sites(row, a, center):
    p = phase_path(row["episode"], row["arm_phase"])
    orig = read(p / "try00/result.json")
    require(
        all(
            orig[k] == a[k]
            for k in (
                "initial_sha",
                "token_sha",
                "hand_sha",
                "motor_sha",
                "trace_sha",
                "velocity_sha",
                "integration_sha",
                "force_sha",
                "steps",
                "deformation",
                "flags",
            )
        ),
        "phase direct drift",
    )
    require(
        transferred_sites(center) == read(p / "placement.json")["offsets"][1:]
        and row["tilt_search"] == slope(p),
        "phase projection drift",
    )
    if "fine_search" in row:
        prev = tilt_path(row["episode"], row["arm_phase"])
        require(
            read(prev / "try00/result.json")["integration_sha"] == a["integration_sha"]
            and row["fine_search"] == bracket(prev),
            "fine placement drift",
        )
        return row["fine_search"]["sites"]
    return row["tilt_search"]["sites"]


TILT_BASE = archive("tilt", "0331")


def tilt_path(ep, phase):
    require(TILT_BASE is not None, "missing tilt parent")
    return TILT_BASE / "cases" / f"dojo_H01-{ep}-tilt{phase}"


def bracket(p):
    exhausted(p)
    xy = np.asarray(read(p / "placement.json")["offsets"])
    logs = [read(p / f"try{i:02}/result.json") for i in range(len(xy))]
    pairs = []
    for i, a in enumerate(logs):
        if (
            not a["accepted"]
            or a["carton_support"]["warnings"]
            or not a["carton_review"]["warnings"]
        ):
            continue
        for j, b in enumerate(logs):
            if (
                not b["accepted"]
                or b["carton_review"]["warnings"]
                or not b["carton_support"]["other_ticks"]
            ):
                continue
            if abs(np.linalg.norm(xy[i] - xy[j]) - 0.01) < 1e-7:
                pairs.append((a["carton_review"]["peak_deg"], i, j))
    pairs.sort()
    require(len(pairs) >= 3, "too few adjacent anchors")
    sites = []
    for weight in (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875):
        for _, i, j in pairs:
            trial = xy[i] + weight * (xy[j] - xy[i])
            if np.linalg.norm(np.array(xy.tolist() + sites) - trial, axis=1).min() < 1e-7:
                continue
            sites.append(trial.tolist())
            if len(sites) == 13:
                return dict(pairs=[list(v) for v in pairs], sites=sites)
    raise ValueError("no fresh sites")


def fine(out, ep, phase):
    row, q, b, h = tilt(out, ep, phase)
    row.update(
        fine_search=bracket(tilt_path(ep, phase)),
        prediction="Test whether local XY interpolation can retain bilateral support while reducing carton tilt below the existing limit. No new body or hand commands.",
    )
    return row, q, b, h
