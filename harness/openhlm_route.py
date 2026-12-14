"""Post-release V2 leg planner following a tabletop clearance constraint in mode0."""

import numpy as np
from openhlm_wrist import build as wrist
from openhlm_turn import old, base
from mobile import config, targets, scheduled
from sonic_transfer.source import model
from sonic_transfer.common import require, sha, read, digest, PLAN, NET


def build(out, gain, *, xy_gain=1.0):
    row, q, b, h = wrist(out, 1.0, xy_gain=xy_gain)
    m = model(out)
    cfg = config(gain)
    # Clamp route only, actual scene, source motion and fidelity targets remain unchanged.
    edge = m.body("black_table").pos[1] - m.geom("black_table").size[1]
    cfg.update(start=1270, full=True, table_y_limit=float(edge - 0.26))
    row.update(
        mobile=cfg,
        local_sha=digest(targets(m, b)),
        reference=row["reference"]
        + " After release use online SONIC V2 leg planning through mode0, keep observed upper body and measured heading reference.",
        prediction="A feedback return route offset from the table should eliminate hip strike, while retaining upright placement and measured source fidelity.",
    )
    return row, q, b, h


def freeze(folder, record, files):
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "wrist baseline")
    meta = read(base / "experiment.json")
    hashes = read(base / "hashes.json")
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
    files.extend(old / k for k in ("try00/result.json", "done.json"))
    for k in ("scene.xml", "reference.npz", "input.npz", "profile.json"):
        require(sha(old / k) == hashes[str(old / k)], "parent drift")
        files.append(old / k)
    stage = record["control"]["stage_interfaces"][0]
    stage.update(
        ik_used=True,
        target_source="source measured joints, offline release IK, measured root feedback",
    )
    require(
        sha(base / "physics.json") == hashes[str(base / "physics.json")]
        and read(base / "execution_audit.json")["passed"]
        and meta["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and all(meta[k] == record[k] for k in ("control", "budget"))
        and meta["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and sha(NET / PLAN) == record["runtime"]["model_hashes"][PLAN],
        "wrist baseline pairing",
    )
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        require(
            all(sha(c / k) == sha(old / k) for k in ["scene.xml", "reference.npz", "input.npz"])
            and read(folder / "physics.json")[c.name] == read(base / "physics.json")[old.name],
            "same setup",
        )
        require(
            r["mobile"]["start"] > r["release"] + 65 + 50 and r["mobile"]["full"],
            "post-release only",
        )
    stage.update(
        target_source=stage["target_source"] + " and post-release closed-loop leg targets",
        lower_body_interface="mode0 remains active, V2 PLAN on CPU from tick 1270. Gain by case, goal 42 ticks ahead, Y at most near table edge minus 26 cm. Seed 17+call index. 15 tick update interval. Same SONIC 1.0 decoder.",
    )
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only post-release return leg controller. V2 PLAN leg and orientation references in mode0, upper body reference and hands unchanged. Same frozen scene, active XY placement retries and acceptance. Gain only between planner cases. No turn step IK."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "openhlm_route.build, mobile.Mobile and runner.proposals"
    )
    record["budget"]["feedback_calls"] = (
        str(len(scheduled(r["mobile"], r["ticks"])))
        + " PLAN calls per complete direct episode, none in XY placement or certification."
    )
