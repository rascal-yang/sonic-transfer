"""Choose one recovery factor per audited pickup failure. No gate or mesh changes."""

from pathlib import Path
import tempfile
import numpy as np
from grail_screen import transfer, ROOT, sha, read, require, model, preflight
from sonic_transfer.common import digest
from sonic_transfer.simulation import robot_overlap
import mujoco as mj

BASE = ROOT / "experiments/2026-12/14/20261214_0425_humano_replay"
RULES = {
    "edge": "Move robot origin in Y by the excess of the failed G center beyond a one-radius plus 20 mm inset. Keep table, original bottle, hand and relative body references unchanged.",
    "hold80": "Set closing gain from 0.75 to 0.80 for failed demonstrations with at least 10 lifted opposition ticks in a quality-passing trial. Keep hand timing, stance and full body reference unchanged.",
}


def prev(key):
    require(key and Path(key).name == key and key not in (".", ".."), "key")
    return BASE / "cases" / f"grail_{key}-transfer"


def classify(p):
    r = read(p / "profile.json")
    done = read(p / "done.json")
    if done["selected"]:
        return dict(rule="skip", reason="already certified")
    require(done["reason"] == "exhausted" and done["attempts"] == 14, "unfinished parent")
    a = [read(p / f"try{i:02}/result.json") for i in range(14)]
    require(
        all(
            x["status"] == "complete"
            and not x["accepted"]
            and x["token_sha"] == a[0]["token_sha"]
            and x["hand_sha"] == r["hand_sha"]
            for x in a
        ),
        "parent execution",
    )
    placement = read(p / "placement.json")
    require(
        placement["parent"] == a[0]["trace_sha"] and len(placement["offsets"]) == 14,
        "parent projection",
    )
    for i, xy in enumerate(placement["offsets"]):
        require(read(p / f"try{i:02}/plan.json")["offset"] == xy, "position drift")
    offset = placement["offsets"][1]
    with np.load(r["grail_data"]) as z:
        edge = float(z["table_pos"][1] + z["table_size"][1] * 0.5)
        radius = float(np.linalg.norm(z["vertices"][:, :2], axis=1).max())
        require(
            0.025 < radius < 0.055 and np.allclose(r["object_start"], z["obj"][0]), "dimensions"
        )
    center = r["object_start"][1] + offset[1]
    cue = r["closure"] + 65
    event = next(e for e in a[1]["grip_review"]["events"] if e["tick"] == cue)
    drop = r["object_start"][2] - event["z"]
    best = max((x["held_frames"] for x in a if x["quality"]), default=0)
    facts = dict(
        center_y=center,
        edge_y=edge,
        center_drop_m=drop,
        radius=radius,
        best_quality_lift_ticks=best,
        center_first_touch=a[1]["first_touch"],
    )
    if center > edge and drop > 0.15 and not a[1]["contact_frames"]:
        return dict(rule="edge", dy=float(edge - radius - 0.02 - center), **facts)
    if best >= 10:
        return dict(rule="hold80", **facts)
    return dict(rule="skip", reason="neither unsupported center nor quality lift", **facts)


def modify(q, b, h, e):
    if e["rule"] == "edge":
        q[1] += e["dy"]
        b[:, 1] += e["dy"]
    else:
        require(e["rule"] == "hold80", "rescue rule")
        h[:, 7:] *= 0.80 / 0.75


def build(out, key, rule):
    p = prev(key)
    e = classify(p)
    require(rule in RULES and e["rule"] == rule, "ineligible rescue")
    r, q, b, h = transfer(out, key)
    del r["grail_ranked"]
    modify(q, b, h, e)
    r.update(
        rescue=e,
        change=rule,
        prediction=RULES[rule],
        start_y=0.06 + e.get("dy", 0),
        closure_gain=0.80 if rule == "hold80" else 0.75,
    )
    r["reference"] += (
        f" Relative to this recipe apply {RULES[rule]} Effective Y shift from source {r['start_y']:.12f} m."
    )
    return r, q, b, h


def freeze(folder, record, files):
    audit = read(BASE / "execution_audit.json")
    frozen = read(BASE / "hashes.json")
    old = read(BASE / "experiment.json")
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "parent contract")
    require(
        audit["passed"]
        and all(record[k] == old[k] for k in ("control", "budget", "runtime"))
        and all(
            record["physics"][k] == old["physics"][k]
            for k in (
                "pd_parameters",
                "acceptance_thresholds",
                "physics_dt_s",
                "control_dt_s",
                "safety_gates",
                "action_permissions",
            )
        ),
        "parent baseline",
    )
    files.extend(
        BASE / k
        for k in (
            "contract.sha256",
            "execution_audit.json",
            "experiment.json",
            "physics.json",
            "runtime.json",
            "hashes.json",
            "selection.json",
        )
    )
    rows = record["cases"]
    rule = rows[0]["change"]
    require(rule in RULES and len({r["raw_sha"] for r in rows}) == len(rows), "rule or duplicate")
    for r in rows:
        p = prev(r["source_key"])
        cur = folder / "cases" / r["name"]
        e = classify(p)
        prior = read(p / "profile.json")
        require(
            r["change"] == e["rule"] == rule
            and r["rescue"] == e
            and read(p / "done.json") == audit["cases"][p.name],
            "parent outcome",
        )
        for f in [
            BASE / "physics.json",
            Path(prior["grail_data"]),
            Path(prior["raw"]),
            *[
                p / k
                for k in (
                    "input.npz",
                    "scene.xml",
                    "profile.json",
                    "reference.npz",
                    "static_contact.json",
                )
            ],
        ]:
            require(sha(f) == frozen[str(f)], "parent inputs")
            files.append(f)
        files.extend(
            [
                p / "done.json",
                p / "placement.json",
                *sorted(p.glob("try*/result.json")),
                *sorted(p.glob("try*/plan.json")),
            ]
        )
        require(
            sha(cur / "scene.xml") == sha(p / "scene.xml")
            and read(folder / "physics.json")[cur.name] == read(BASE / "physics.json")[p.name],
            "physical change",
        )
        require(
            all(
                r[k] == prior[k]
                for k in (
                    "source",
                    "instruction",
                    "target",
                    "task",
                    "lane",
                    "raw_sha",
                    "revision",
                    "side",
                    "bend",
                    "roll_prep",
                    "ramp_ticks",
                    "closure",
                    "prefix",
                    "tail",
                    "ticks",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and all(
                np.array_equal(r[k], prior[k])
                for k in ("object_start", "source_end_axis", "source_end_z")
            ),
            "source changes",
        )
        with (
            np.load(p / "input.npz") as z,
            np.load(p / "reference.npz") as ref,
            np.load(cur / "reference.npz") as actual,
        ):
            q, b, h = (z[k].copy() for k in ("initial", "body", "hands"))
            modify(q, b, h, e)
            require(
                all(
                    digest(v) == r[k + "_sha"]
                    for k, v in (("initial", q), ("body", b), ("hand", h))
                )
                and all(np.array_equal(actual[k], ref[k]) for k in ref.files),
                "unexpected command or scoring change",
            )
        require(
            r["start_y"] == prior["start_y"] + e.get("dy", 0)
            and r["closure_gain"] == (0.8 if rule == "hold80" else prior["closure_gain"]),
            "effective parameters",
        )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis=RULES[rule],
        planned_changes=[
            RULES[rule],
            "Re-encode the full action at original bottle XY. On failure rerun measured G center and 12 neighbors with that tape. Position schedules can differ. Selected failures only, no population inference.",
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_rescue.build from frozen 0425. Source poses and hands accessible. No source whole-body tokens. Online mode0 then exact decoder. No IK."
    )


def candidates():
    for p in sorted((BASE / "cases").iterdir()):
        e = classify(p)
        key = read(p / "profile.json")["source_key"]
        yield key, e


if __name__ == "__main__":
    for key, e in candidates():
        if e["rule"] != "skip":
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                r, q, b, h = build(out, key, e["rule"])
                m = model(out)
                preflight(m, r, q, b, h)
                d = mj.MjData(m)
                d.qpos[:] = q
                mj.mj_forward(m, d)
                require(not robot_overlap(m, d), "overlap")
        print(key, e["rule"], round(e.get("dy", 0), 4), e.get("best_quality_lift_ticks"))
