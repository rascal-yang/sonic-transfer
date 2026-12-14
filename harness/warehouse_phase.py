"""Reposition a failed I04 transfer from its measured digit closure while retaining commands."""

from pathlib import Path
import numpy as np
from warehouse_hold import build as settled
from warehouse import model, GRIP, landmarks
from sonic_transfer.common import read, require, ROOT, digest, sha, indices, BODY, HAND
from tools.review_warehouse import phase

base = ROOT / "experiments/2026-12/14/20261214_0238_humano_replay"
old = base / "cases/dojo_I04-2-settle"
path = old / "try10"


def projection():
    m = model(old)
    with (
        np.load(path / "frames.npz") as f,
        np.load(path / "commands.npz") as z,
        np.load(old / "reference.npz") as ref,
    ):
        x = f["qpos"]
        h = z["hands"]
        a = read(path / "replay.json")
        require(
            a["exact"]
            and a["certified"]
            and digest(x) == a["trace_sha"]
            and digest(h) == a["hand_sha"],
            "projection source",
        )
        review = phase(m, x, h, ref["measured"])
    require(
        review["warnings"] == ["warehouse_handle_phase"] and review["aligned_ticks"] == 0,
        "repair scope",
    )
    i = review["first_grip"]
    poses = x[i : i + 35]
    p = landmarks(m, np.c_[poses[:, :7], poses[:, indices(m, BODY)]], poses[:, indices(m, HAND)])[
        :, 1, 1:3, :
    ].mean(1)
    tip = np.median(p, axis=0)
    # Forefinger and middle finger should meet the approaching surface, not pass its centre.
    contact = GRIP[:2] + np.array([0, -0.035])
    reset = np.asarray(read(path / "plan.json")["offset"])
    center = reset + contact - tip[:2]
    sites = [
        (center + 0.01 * np.array(v)).tolist()
        for v in [
            (0, 0),
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
            (0, -2),
            (0, 2),
            (-2, 0),
            (2, 0),
        ]
    ]
    return dict(
        closure=i,
        contact=contact.tolist(),
        tip=tip.tolist(),
        center=center.tolist(),
        sites=sites,
        reference=str(path),
        review=review,
    )


def build(out, tip=False):
    row, q, b, h = settled(out)
    row.update(
        factory_phase=projection(),
        prediction="Move the lever encounter from arm raise to actual finger closure. Preserve generated commands and passage gates.",
    )
    if tip:
        f = row["factory_phase"]
        # Move the grip from lever midpoint to the last 15 mm of the free end.
        f["tip"] = True
        f["sites"] = [
            (np.asarray(f["center"]) + 0.01 * np.asarray(v)).tolist()
            for v in (
                (-6, 0),
                (-7, 0),
                (-8, 0),
                (-9, 0),
                (-5, 0),
                (-4, 0),
                (-3, 0),
                (-6, -1),
                (-7, -1),
                (-8, -1),
                (-6, 1),
                (-7, 1),
                (-8, 1),
            )
        ]
        row["prediction"] = (
            "Reduce engagement impulse by meeting the free end of the 15 cm lever, retaining the measured closure phase and frozen commands."
        )
    return row, q, b, h


def freeze(folder, record, files):
    tip = record["cases"][0]["factory_phase"].get("tip")
    base, old = parent(tip)
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "parent freeze")
    prev = read(base / "experiment.json")
    frozen = read(base / "hashes.json")
    files.extend(
        base / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "physics.json",
        )
    )
    files.extend(path / k for k in ("frames.npz", "commands.npz", "replay.json", "plan.json"))
    files.extend(old / k for k in ("try00/result.json", "done.json"))
    for k in ("scene.xml", "profile.json", "input.npz", "reference.npz"):
        require(sha(old / k) == frozen[str(old / k)], "baseline input")
        files.append(old / k)
    (r,) = record["cases"]
    c = folder / "cases" / r["name"]
    require(
        sha(base / "physics.json") == frozen[str(base / "physics.json")]
        and read(base / "execution_audit.json")["passed"]
        and read(base / "physics.json")[old.name] == read(folder / "physics.json")[c.name]
        and all(sha(c / k) == sha(old / k) for k in ("scene.xml", "input.npz", "reference.npz"))
        and prev["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and prev["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and all(prev[k] == record[k] for k in ("control", "budget")),
        "warehouse pairing",
    )
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=r["prediction"],
        planned_changes=[
            "Change only robot placement retries on fixed regenerated commands after confirming identical direct execution. Center computed from measured index and middle fingertips in the first 35 ticks after closure and front of lever. Retain same 65-tick tail and all physical and motion gates. Same offline handle phase publication audit on both batches, applied before selecting this time."
        ],
    )
    record["pipeline"].update(
        planner_identity_and_prompt_hash="warehouse_phase.projection deterministic",
        allowed_retry_changes=["XY only, contact-based center and 12 neighbors"],
    )
    record["metrics"]["phase_gate"] = (
        "tools/review_warehouse.py checks command (>0.5rad), measured reference and execution (>0.4rad) mean right index/middle flexion simultaneously. Require >=2 geometrical handle contacts within this phase, first angle <=.15 and >=.03rad gain over window. Raw forces continue to gate physical success."
    )

    if tip:
        files.extend(old / f"try{i:02d}" / "result.json" for i in range(1, 14))
        require(
            read(old / "done.json")["attempts"] == 14
            and read(old / "profile.json")["factory_phase"]["center"]
            == r["factory_phase"]["center"],
            "closure source",
        )
        record["purpose"]["planned_changes"] = [
            "Only XY retry locations, 3–9 cm toward the free end and 0 or ±1 cm in Y from the previous measured closure center. Same direct path, commands, hold, acceptance and independent validation."
        ]
        record["pipeline"].update(
            allowed_retry_changes=["XY only, 13 sites around free end of lever"],
            planner_identity_and_prompt_hash="warehouse_phase.build tip=True",
        )


def parent(tip):
    if tip:
        folder = ROOT / "experiments/2026-12/14/20261214_0245_humano_replay"
        return folder, folder / "cases/dojo_I04-2-phase"
    return base, old


def verify(a, row):
    _, old = parent(row["factory_phase"].get("tip"))
    prior = read(old / "try00/result.json")
    for k in (
        "integration_sha",
        "motor_sha",
        "trace_sha",
        "token_sha",
        "hand_sha",
        "force_sha",
        "warehouse",
        "metrics",
        "deformation",
    ):
        require(a[k] == prior[k], "reproduction drift " + k)
