"""Recover rejected LocoManiLab close/open motions at nearby robot resets."""

import json
from pathlib import Path
import numpy as np
from sources import DAY, E, HINGE
from sonic_transfer.common import read, sha, require
from sonic_transfer.quality import LIMITS

base = DAY / "20261213_1651_multi_sonic_humano"


def build(out, lane):
    from adapters import locobuild
    from tools.training import loco_hands

    require(lane in ("sonic", "heft"), "paired cycle")
    r, q, b, h = locobuild(out, lane)
    path = Path(r["raw"])
    pose = np.load(out / "reference.npz")["pose"]
    measured = loco_hands(path, pose)
    np.savez_compressed(out / "reference.npz", pose=pose, measured=measured)
    src = E / "g1_backend/g1_bridge"
    r.update(
        cycle_fine=True,
        inputs=list(
            map(
                str,
                [
                    src / "recording/g1_fk.py",
                    src / "recording/features.py",
                    path.parent / "info.json",
                    path.parent / "episodes.jsonl",
                    Path(__file__).parent / "tools/training.py",
                ],
            )
        ),
        reference="Frozen cycle body and hand targets. Unsmoothed original joints and measured fingers by name, original quaternion and fixed root XYZ for source review. No IK or original tokens.",
        prediction="Small robot XY shifts may reduce contact against the room and fixture without losing hand-driven close and re-open.",
    )
    return r, q, b, h


def sites():
    return [
        [x / 1000, y / 1000]
        for x, y in [
            (0, -10),
            (0, 10),
            (-10, 0),
            (10, 0),
            (0, -20),
            (-10, -10),
            (10, -10),
            (-10, 10),
            (10, 10),
            (0, 5),
            (0, -5),
            (-20, 0),
            (20, 0),
        ]
    ]


def match(folder, record, files):
    rows = record["cases"]
    require(all(r.get("cycle_fine") for r in rows), "separate cycle cohort")
    for k, v in read(base / "contract.sha256").items():
        require(sha(base / k) == v, "historical cycle contract")
    meta = read(base / "experiment.json")
    audit = read(base / "execution_audit.json")
    frozen = read(base / "hashes.json")
    require(
        audit["passed"]
        and sha(base / "physics.json") == frozen[str(base / "physics.json")]
        and meta["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and all(meta["physics"]["acceptance_thresholds"][k] == v for k, v in LIMITS.items())
        and meta["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())),
        "historical cycle settings",
    )
    files.extend(
        base / k
        for k in [
            "contract.sha256",
            "experiment.json",
            "hashes.json",
            "physics.json",
            "execution_audit.json",
        ]
    )
    for r in rows:
        c = base / "cases" / r["lane"]
        p = folder / "cases" / r["name"]
        for k in ["scene.xml", "input.npz", "profile.json"]:
            require(sha(c / k) == frozen[str(c / k)], "invalid cycle case")
            files.append(c / k)
        prior = read(c / "profile.json")
        a = read(c / "try00/result.json")
        old = read(c / "try00/replay.json")
        require(
            old["exact"]
            and all(old["matched"].values())
            and old["integration_sha"] == a["integration_sha"]
            and a["physical"]
            and not a["quality"],
            "historical failed anchor",
        )
        files.extend(c / "try00" / f for f in ["result.json", "replay.json"])
        require(
            all(
                r[k] == prior[k]
                for k in (
                    "initial_sha",
                    "body_sha",
                    "hand_sha",
                    "ticks",
                    "raw_sha",
                    "lane",
                    "episode",
                    "task",
                    "instruction",
                    "revision",
                )
            )
            and sha(c / "scene.xml") == sha(p / "scene.xml")
            and read(base / "physics.json")[r["lane"]] == read(folder / "physics.json")[p.name],
            "cycle pairing",
        )
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            f"Only new robot XY positions in meters {sites()} on the matched cycle input. Direct mode0 must reproduce archived motor, integration, state, force, token and hand hashes. Same control, clock, scene, PD and physical gates. Expand original four placement retries to 13. Additional source motion/hand review and close/open publication check only. No source latent reuse."
        ],
    )
    record["metrics"]["cycle_review"] = (
        "Require hand force before first 90% crossing down, and on reopening between closed interval and 80% crossing. Last 15 open fractions >=80% with <=5 percentage points span. Retain physical results separately."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "lid_cycle.py small XY neighborhood, no prompt"
    )


def verify_direct(row, a):
    old = read(base / "cases" / row["lane"] / "try00/result.json")
    for k in (
        "steps",
        "initial_sha",
        "hand_sha",
        "motor_sha",
        "integration_sha",
        "trace_sha",
        "velocity_sha",
        "token_sha",
        "force_sha",
        "physical",
        "metrics",
        "mode",
    ):
        require(a[k] == old[k], "cycle direct drift " + k)


def review(m, x, forces, a):
    frac = -x[:, m.joint(HINGE).qposadr[0]] / 1.51844
    contact = forces[:, 0].reshape(-1, 4).max(1) > 0.1
    require(len(frac) == len(contact) and np.isfinite(frac).all(), "cycle force clock")
    t = a["closed_at"]
    drop = np.flatnonzero(frac < 0.90)
    opened = np.flatnonzero((np.arange(len(frac)) >= t + 5) & (frac >= 0.80))
    before = np.flatnonzero(contact[: drop[0] + 1]) if len(drop) else []
    after = np.flatnonzero(contact[t + 5 : opened[0] + 1]) + t + 5 if t >= 0 and len(opened) else []
    flags = []
    if t < 0:
        flags.append("close_threshold_not_held")
    if not len(before):
        flags.append("missing_closing_contact")
    if t >= 0 and not len(opened):
        flags.append("opening_threshold_not_reached")
    elif t >= 0 and not len(after):
        flags.append("missing_opening_contact")
    if np.ptp(frac[-15:]) > 0.05 or np.min(frac[-15:]) < 0.8:
        flags.append("unstable_end")
    return dict(
        first_below_90=int(drop[0]) if len(drop) else None,
        first_reopened_80=int(opened[0]) if len(opened) and t >= 0 else None,
        contact_before_90=len(before),
        contact_reopening=len(after),
        min_tail=float(min(frac[-15:])),
        tail_span=float(np.ptp(frac[-15:])),
        warnings=flags,
    )
