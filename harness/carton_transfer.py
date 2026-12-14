"""Matched H01 bilateral grasp probes with the original 13-point standoff sweep."""

import json
import numpy as np
from sonic_transfer.common import ROOT, read, require, sha
from sonic_transfer.source import model
from tools.carton_ik import base_dir, narrow

parent = ROOT / "experiments/2026-12/14/20261214_0104_humano_replay_02"
original = parent / "cases/dojo_H01-7-in3-spacing"
source = base_dir / "cases/dojo_H01-7-h50"
distances = [(i, 0) for i in range(3, 16)]


def offsets(delta):
    xy = np.asarray(delta)
    require(xy.shape == (2,) and np.isfinite(xy).all(), "carton projection")
    return (xy + 0.01 * np.array(distances)).tolist()


def build(out, cm):
    from adapters import carton_lift

    require(cm in (4, 5, 6), "compression")
    r, q, b, h = carton_lift(out, 7, cm)
    r.update(
        carton_spacing=True,
        prediction="Relative to 3 cm, increasing compression may retain bilateral load after tick 420 and lift at the same standoff sweep. Risk of excessive external or grasp force.",
    )
    return r, q, b, h


def check(folder, record, files):
    yaw = any("carton_yaw" in r for r in record["cases"])
    require(all(("carton_yaw" in r) == yaw for r in record["cases"]), "mixed yaw")
    for old in (original, source):
        root = old.parents[1]
        for f, h in read(root / "contract.sha256").items():
            require(sha(root / f) == h, "carton anchor")
        frozen = read(root / "hashes.json")
        audit = read(root / "execution_audit.json")
        require(
            audit["passed"]
            and audit["cases"][old.name] == read(old / "done.json")
            and not audit["cases"][old.name]["selected"],
            "unverified parent",
        )
        files.extend(
            root / f
            for f in ("contract.sha256", "experiment.json", "hashes.json", "execution_audit.json")
        )
        for f in [
            root / "physics.json",
            *[old / k for k in ("profile.json", "input.npz", "scene.xml", "reference.npz")],
        ]:
            require(sha(f) == frozen[str(f)], "parent drift")
            files.append(f)
    base = read(parent / "experiment.json")
    prior = read(original / "profile.json")
    plan = read(original / "placement.json")
    files.extend([original / "placement.json", original / "try00/result.json"])
    require(
        plan["parent"] == read(original / "try00/result.json")["trace_sha"]
        and np.allclose(
            plan["offsets"][1:],
            offsets(np.asarray(plan["offsets"][1]) - [0.03, 0]),
            atol=1e-12,
            rtol=0,
        ),
        "baseline sweep",
    )
    require(
        base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["budget"] == record["budget"]
        and base["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and base["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "carton control",
    )
    m = model(original)
    with np.load(source / "input.npz") as z, np.load(original / "input.npz") as prev:
        expected, _ = narrow(m, z["body"], z["hands"], 3)
        require(
            np.array_equal(expected, prev["body"]) and np.array_equal(prev["hands"], z["hands"]),
            "carton parent reconstruction",
        )
        for r in record["cases"]:
            new = folder / "cases" / r["name"]
            require(
                r.get("carton_spacing")
                and all(
                    r[k] == prior[k]
                    for k in (
                        "code",
                        "episode",
                        "task",
                        "source",
                        "revision",
                        "initial_sha",
                        "raw_sha",
                        "hand_sha",
                        "ticks",
                        "tail",
                        "prefix",
                        "source_token_copy",
                        "source_token_mix",
                    )
                )
                and all(sha(new / k) == sha(original / k) for k in ("scene.xml", "reference.npz"))
                and read(folder / "physics.json")[new.name]
                == read(parent / "physics.json")[original.name],
                "carton scope",
            )
            expected, audit = narrow(m, z["body"], z["hands"], r["inward_cm"])
            require(
                all(
                    np.all(v["peak_errors_m_rad_and_delta_rad"] < np.array([0.007, 0.017, 0.20]))
                    for v in audit["ik"].values()
                ),
                "carton IK residual",
            )
            if yaw:
                require(r["inward_cm"] == 3, "compression drift")
                expected, _ = turn(m, expected, z["hands"], r["carton_yaw"])
            with np.load(new / "input.npz") as ready:
                require(
                    np.array_equal(expected, ready["body"])
                    and np.array_equal(ready["initial"], prev["initial"])
                    and np.array_equal(ready["hands"], prev["hands"]),
                    "carton reconstruction",
                )
    record["control"] = base["control"]
    record["metrics"] = base["metrics"]
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Change only bilateral wrist compression amplitude relative to H01-7-in3-spacing. Same offline IK orientation targets, ramp 330..370, hands, seed, scene, task, physical and source gates. Fixed regenerated tape per case. Robot XY at measured G +3..15 cm X. Center may vary with new motion. Sparse wrist-in-box diagnostics only."
        ],
    )
    if yaw:
        record["purpose"]["planned_changes"] = [
            "Relative to H01-7-in3-spacing change only wrist yaw reference after the same 3cm bilateral IK, smooth ramp ticks 330..370 then held to end. No change to finger commands, clock, legs, physics, acceptance or source-quality limits. Recompute measured G center, robot offsets +3..15cm X as before. Sparse box-relative samples only."
        ]
        record["control"]["stage_interfaces"][0]["target_source"] += (
            " Symmetric yaw after offline IK."
        )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "carton_transfer.py with tools/carton_ik.py, no prompt"
    )


def turn(m, body, hands, amount, last_low=388):
    """Rotate about the local wrist yaw axes inward. Preserve all other joint references."""
    from sonic_transfer.common import BODY
    from adapters import landmarks
    from clearance import profile

    require(amount in (20, 35, 45, 55, 65), "carton yaw")
    cols = [7 + list(BODY).index(s + "_wrist_yaw_joint") for s in ("left", "right")]
    out = body.copy()
    start, stop = last_low - 58, last_low - 18
    require(start >= 65 and last_low < len(hands) - 35, "carton phase")
    weight = profile(
        len(body), [(0, 0), (start, 0), (stop, amount / 100), (len(body) - 1, amount / 100)]
    )
    out[:, cols] += weight[:, None] * np.array([-1, 1])
    for i in cols:
        lo, hi = m.jnt_range[m.joint(BODY[i - 7]).id]
        require(np.all((lo <= out[:, i]) & (out[:, i] <= hi)), "wrist range")
    require(np.array_equal(body[: start + 1], out[: start + 1]), "yaw changed pre-grasp")

    def span(x):
        p = landmarks(m, x, hands)[:, :, 1:3].mean(2)
        return p[:, 1, 1] - p[:, 0, 1]

    delta = span(out) - span(body)
    require(np.max(delta[stop + 10 :]) < 0, "fingers did not turn inward")
    return out, dict(
        span_change_m=np.percentile(delta[stop + 10 :], [0, 50, 100]),
        columns=cols,
        signs=[-1, 1],
        ramp=[start, stop],
        peak_change_rad=amount / 100,
    )


def angled(out, amount):
    from adapters import carton_lift

    r, q, b, h = carton_lift(out, 7, 3)
    b, a = turn(model(out), b, h, amount)
    r.update(
        carton_spacing=True,
        carton_yaw=amount,
        orientation_plan=a,
        prediction="Point distal fingers toward the sides of the carton to move pressure away from the wrist pitch links and limit pitching. Check final upright clearance with both hands holding.",
    )
    r["reference"] += (
        f" After IK only wrist yaw changes by -/+{amount / 100} rad smoothly between ticks 330 and 370 through end."
    )
    return r, q, b, h


certified = ROOT / "experiments/2026-12/14/20261214_0143_humano_replay"
template = certified / "cases/dojo_H01-7-yaw35-lateral"


def transferred_sites(xy):
    from placement_refine import origins

    sites = np.array(origins["H01-7-yaw35-lateral"][2])
    require(sites.shape == (13, 2) and np.isfinite(xy).all(), "carton search")
    return (np.array(xy) + 0.01 * sites).tolist()


def transfer(out, ep):
    from adapters import carton_lift

    r, q, b, h = carton_lift(out, ep, 3)
    t = r["offline_ik"]["last_low"]
    b, a = turn(model(out), b, h, 35, t)
    require(
        all(
            np.all(v["peak_errors_m_rad_and_delta_rad"] < np.array([0.007, 0.017, 0.20]))
            for v in r["offline_ik"]["ik"].values()
        ),
        "carton IK residual",
    )
    r.update(
        carton_transfer=True,
        carton_yaw=35,
        orientation_plan=a,
        prediction="Test if symmetric opposing fingers near the carton center retain the lift at new source phase times with fixed compression and yaw angle. Wrist and elbow impacts, non-upright lifts and source deviation may exclude even stable lifts.",
    )
    r["reference"] += (
        f" Apply same wrist yaw change of -/+.35 rad in IK ramp at ticks {t - 58}..{t - 18} through end. Same 13 stances relative to measured G as H01-7-yaw35-lateral."
    )
    return r, q, b, h


def match_transfer(folder, record, files):
    import tempfile
    from pathlib import Path

    if any(r.get("resume_carton") for r in record["cases"]):
        require(len(record["cases"]) == 1, "resume separate batch")
    for f, h in read(certified / "contract.sha256").items():
        require(sha(certified / f) == h, "carton template")
    frozen = read(certified / "hashes.json")
    base = read(certified / "experiment.json")
    prior = read(template / "profile.json")
    audit = read(certified / "execution_audit.json")
    replay = read(template / "try01/replay.json")
    require(
        audit["passed"]
        and audit["cases"][template.name]["selected"] == "try01"
        and replay["certified"]
        and all(replay["matched"].values()),
        "missing anchor",
    )
    files.extend(
        certified / k
        for k in ("hashes.json", "contract.sha256", "experiment.json", "execution_audit.json")
    )
    files.extend(template / k for k in ("placement.json", "try01/replay.json"))
    for f in [
        certified / "physics.json",
        *[template / k for k in ("scene.xml", "input.npz", "reference.npz", "profile.json")],
    ]:
        require(sha(f) == frozen[str(f)], "template inputs")
        files.append(f)
    with tempfile.TemporaryDirectory() as temp, np.load(template / "input.npz") as z:
        _, q, b, h = transfer(Path(temp), 7)
        require(
            all(np.array_equal(x, z[k]) for x, k in [(q, "initial"), (b, "body"), (h, "hands")]),
            "carton method must reconstruct approved reference",
        )
    xy = read(template / "placement.json")["offsets"][1:]
    require(
        np.allclose(xy, transferred_sites(np.array(xy[0]) + [0.03, 0.01]), atol=1e-12, rtol=0),
        "carton XY order",
    )
    require(
        base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["budget"] == record["budget"]
        and base["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and base["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "carton settings",
    )
    for row in record["cases"]:
        p = folder / "cases" / row["name"]
        require(
            row.get("carton_transfer")
            and row["episode"] != 7
            and all(
                row[k] == prior[k]
                for k in (
                    "code",
                    "source",
                    "task",
                    "instruction",
                    "initial_sha",
                    "lift_recovery",
                    "inward_cm",
                    "carton_yaw",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                    "revision",
                )
            )
            and sha(p / "scene.xml") == sha(template / "scene.xml")
            and read(folder / "physics.json")[row["name"]]
            == read(certified / "physics.json")[template.name],
            "H01 transfer drift",
        )
    record["control"] = base["control"]
    record["metrics"] = base["metrics"]
    record["purpose"].update(
        baseline_paths=[str(certified)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Change only H01 demonstration and dependent motion, hands, duration and phase times. Reconstruct 0143 reference, verify clock, reset, physics, gates and XY schedule. Both wrists narrow 3 cm and yaw -/+.35 rad at last low minus 58 to minus 18, H50 fingers. Same measured G offsets for robot XY, same posture and publication gates. No source or historical latent reuse."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "carton_transfer.py with tools/carton_ik.py and placement_refine.py, no prompt"
    )
    if record["cases"][0].get("resume_carton"):
        verify_remaining(folder, record, files)


prior_transfer = ROOT / "experiments/2026-12/14/20261214_0148_humano_replay"
prior_case = prior_transfer / "cases/dojo_H01-3-transfer"


def resume(out):
    r, q, b, h = transfer(out, 3)
    r.update(
        resume_carton=True,
        prediction="Continue the 11 remaining robot XY trials looking for bilateral terminal hold without upper arm contact, using the identical reconstructed direct motion.",
    )
    return r, q, b, h


def remaining(a, choices):
    old = read(prior_case / "try00/result.json")
    require(
        all(
            a[k] == old[k]
            for k in (
                "trace_sha",
                "initial_sha",
                "integration_sha",
                "hand_sha",
                "token_sha",
                "force_sha",
                "steps",
                "velocity_sha",
                "motor_sha",
                "flags",
            )
        )
        and np.array_equal(choices, read(prior_case / "placement.json")["offsets"][1:]),
        "carton resumed direct drift",
    )
    return choices[2:]


def verify_remaining(folder, record, files):
    from carton_review import terminal
    from sonic_transfer.common import digest

    for f, h in read(prior_transfer / "contract.sha256").items():
        require(sha(prior_transfer / f) == h, "prior carton contract")
    hashes = read(prior_transfer / "hashes.json")
    row = record["cases"][0]
    case = folder / "cases" / row["name"]
    for f in ("scene.xml", "input.npz", "reference.npz", "profile.json"):
        require(sha(prior_case / f) == hashes[str(prior_case / f)], "prior inputs")
        files.append(prior_case / f)
    files.extend(
        prior_transfer / k
        for k in (
            "execution_audit.json",
            "contract.sha256",
            "experiment.json",
            "hashes.json",
            "physics.json",
        )
    )
    files.extend(
        prior_case / k
        for k in (
            "placement.json",
            "try00/result.json",
            "try01/result.json",
            "try02/replay.json",
            "try02/frames.npz",
        )
    )
    a = read(prior_case / "try02/replay.json")
    old = read(prior_transfer / "experiment.json")
    log = read(prior_transfer / "execution_audit.json")
    require(
        log["passed"]
        and log["cases"][prior_case.name]["selected"] == "try02"
        and a["certified"]
        and not read(prior_case / "try01/result.json")["accepted"]
        and old["control"] == record["control"]
        and old["budget"] == record["budget"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "prior carton attempts",
    )
    with np.load(prior_case / "try02/frames.npz") as z:
        require(
            digest(z["qpos"]) == a["trace_sha"]
            and terminal(model(prior_case), z["qpos"], a)["warnings"]
            == ["terminal_carton_support"],
            "unverified rejection",
        )
    with np.load(case / "input.npz") as new, np.load(prior_case / "input.npz") as prev:
        require(
            all(np.array_equal(new[k], prev[k]) for k in ("body", "initial", "hands"))
            and sha(case / "reference.npz") == sha(prior_case / "reference.npz"),
            "source changed",
        )
    record["purpose"].update(
        baseline_paths=[str(prior_transfer)],
        planned_changes=[
            "Continue original episode 3 XY list after try02 failed offline training support check. Direct must reproduce all state and control hashes. Only 11 unused sites. Apply same training support audit before selection, unchanged physical and motion rules."
        ],
    )

PUBLICATION = 'Additional publication screen, separate from unchanged physical and motion gates. Exclude if carton local +Z exceeds 45 degrees from world up in any 50Hz state including terminal. Continue G for excluded candidates. Not an estimate of original object pose. Before selection also require last 50 post-tick sampled geometry: bilateral hand or wrist yaw >=45 and final, no other contacts, >=5cm clearance. Same as offline training filter.'
