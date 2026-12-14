"""Append compact facts from audited pickup trials. Never promote an observation to general guidance."""

import fcntl, json, sys, tempfile, os
from pathlib import Path

here = Path(__file__).resolve().parents[1]
root = here.parents[1]
memory = root / "policy_memory/grasp_learning"


def read(p):
    return json.loads(p.read_text())


def lifts(case, row):
    e = case.parents[1]
    carton = row["task"] == "carton"
    done = read(case / "done.json")
    prior = None
    for f in sorted(case.glob("try*/result.json")):
        a = read(f)
        p = f.parent
        key = "_".join([e.name, case.name, p.name])
        cert = done["selected"] == p.name
        if cert and not read(p / "replay.json")["certified"]:
            raise ValueError(p)
        metrics = {
            k: a[k]
            for k in (
                "steps",
                "contact_frames",
                "first_touch",
                "physical",
                "quality",
                "flags",
                "metrics",
                "max_clearance",
                "end",
                "both_tail",
                "contact_tail",
                "held_frames",
                "lift_review",
                "carton_review",
                "carton_support",
                "deformation",
                "token_sha",
                "hand_sha",
            )
            if k in a
        }
        conclusion = (
            "Independently certified in this scene."
            if cert
            else "Physical and motion gates passed but terminal carton contacts or clearance failed independent review."
            if a.get("carton_support", {}).get("warnings")
            else "Physical and motion gates passed but carton tilt exceeded the independent publication limit."
            if a["accepted"] and a.get("carton_review", {}).get("warnings")
            else "Task met but quality exceeded."
            if a["physical"]
            else "Unable to retain the object above the required clearance through the terminal window."
            if a["status"] == "complete"
            else "Incomplete motion."
        )
        yield dict(
            id=key,
            time=a["ended_at"],
            prompt_version="human_prior_v7",
            stage="physics",
            object="0.8kg Dojo carton" if carton else "25g Dojo horizontal marker",
            robot="HUMANO G1 Dex3 SONIC 1.0 CPU, " + a["mode"],
            source_reference=row["raw"],
            asset=str(case / "scene.xml"),
            code_snapshot=str(e / "snapshot"),
            human_strategy="Oppose both closed hands on lateral box faces before lifting."
            if carton
            else "Oppose thumb to fingers around the pen body and lift.",
            hypothesis=row.get("prediction", "Try contact-aligned XY under a fixed grasp."),
            previous_attempt=prior,
            changed_parameters=dict(
                xy=read(p / "plan.json")["offset"], case=case.name, blend=row.get("lift_recovery")
            ),
            predicted_observations="5 cm clearance with bilateral contact for at least 45/50 last ticks."
            if carton
            else "3 cm held clearance without support for 25 end ticks.",
            observed_metrics=metrics,
            stop_reason=done["reason"] if cert else a["status"],
            evidence_paths=list(
                map(str, [f, p / "plan.json", case / "profile.json", e / "experiment.json"])
            ),
            result="success" if cert else "failure" if a["status"] == "complete" else "unknown",
            reflection=dict(
                supported=conclusion,
                uncertain="Geometry and control from isolated layout only.",
                rejected="Peak clearance alone proves lift.",
                next="Inspect bilateral timing or opposition and slip before varying finger control.",
            ),
            experience_status="observed",
            applicability="Dojo " + row["code"] + " Dex3 only",
        )
        prior = key


def records(exp):
    e = Path(exp).resolve()
    if not read(e / "execution_audit.json")["passed"]:
        raise ValueError("missing audit")
    for case in sorted((e / "cases").iterdir()):
        row = read(case / "profile.json")
        if row["task"] in {"carton", "marker"}:
            yield from lifts(case, row)
            continue
        stereo = row.get("lane") == "hiw_stereo"
        trash = row.get("lane") == "trash" or stereo
        if row["task"] != "bottle" and not trash:
            continue
        done = read(case / "done.json")
        prior = None
        if "treatment" in row:
            lineage = Path(row["treatment"]["parent"])
            date = lineage.parts[0][:8]
            base = root / "experiments" / (date[:4] + "-" + date[4:6]) / date[6:] / lineage
            if not (base / "try00/result.json").is_file():
                raise ValueError(str(base))
            prior = "_".join([base.parents[1].name, base.name, "try00"])
        for p in sorted(case.glob("try*/result.json")):
            d = read(p)
            plan = read(p.parent / "plan.json")
            ident = "_".join([e.name, case.name, p.parent.name])
            bad = not trash and "grail_data" not in row
            cert = done["selected"] == p.parent.name
            if cert and not (d["accepted"] and read(p.parent / "replay.json")["certified"]):
                raise ValueError(ident)
            metrics = {
                k: d[k]
                for k in [
                    "steps",
                    "status",
                    "physical",
                    "quality",
                    "flags",
                    "metrics",
                    "max_lift",
                    "carried",
                    "above_bin",
                    "held_frames",
                    "grip_peak_tick",
                    "bin_error_end",
                    "opposed_frames",
                    "peak_impacts",
                    "final_opposed",
                    "height_error_m",
                    "axis_error_rad",
                    "deformation",
                    "token_sha",
                    "hand_sha",
                ]
                if k in d
            }
            metrics["peak_digit_N"] = d.get("grip_review", {}).get("peak_digit_N")
            metrics["last_opposed_tick"] = d.get("grip_review", {}).get("last_opposed")
            if not trash:
                metrics["source_orientation_valid"] = not bad
            conclusion = (
                "Invalid target convention, exclude from conclusions."
                if bad
                else "Certified in this layout."
                if cert
                else "Completed object task but exceeded quality limits."
                if d["physical"]
                else "Physical criteria not all met."
            )
            yield dict(
                id=ident,
                time=d["ended_at"],
                prompt_version="human_prior_v7",
                stage="physics",
                object="HIW scene 8, 50g two-cylinder bottle and circular bin. Stereo estimates, unknown dynamics."
                if stereo
                else "Uncalibrated rigid trash bag proxy"
                if trash
                else "GRAIL pickup_table bottle, 0.1 kg convex hull on fixed table",
                robot="HUMANO G1 Dex3, SONIC 1.0 CPU "
                + (
                    "mode0 with velocity planner then fixed commands"
                    if row.get("mobile", {}).get("full")
                    else "mode0 to mode1 then fixed commands"
                    if "mobile" in row
                    else "mode0 then fixed commands"
                ),
                source_reference=row["raw"],
                asset=str(case / "scene.xml"),
                code_snapshot=str(e / "snapshot"),
                human_strategy="Clear the table edge, approach the neck, wrap left thumb against fingers, lift, move and release over the bin."
                if stereo
                else "Close the left hand around the top of the bag, carry to the bin, then release."
                if trash
                else "Right hand wraps the vessel. Close thumb against fingers as in demonstration, then lift and retain.",
                hypothesis=row["prediction"]
                if stereo or "treatment" in row
                else "WBC finger targets reduce hand error on the same body reference."
                if trash
                else row["prediction"],
                previous_attempt=prior,
                changed_parameters={
                    "treatment": row.get("treatment"),
                    "gain": row.get("closure_gain"),
                    "approach": row.get("approach", "default"),
                    "mobile": row.get("mobile"),
                    "swing_height": row.get("step_plan", {}).get("swing_height"),
                    "start_y": row.get("start_y", 0),
                    "ramp_ticks": row.get("ramp_ticks"),
                    "hand_interface": row.get("hand_interface"),
                    "xy_offset": plan["offset"],
                    "episode": row["episode"],
                    "mode": d["mode"],
                },
                predicted_observations="Lift >4.5 cm under opposition for >=15 ticks and move >35 cm. Release and settle inside bin under frozen motion gates."
                if stereo or "treatment" in row
                else "Lower hand P95 with named WBC targets, check opposition, transport and containment. All frozen gates apply."
                if trash
                else "Opposition on at least 40 of last 50 ticks with lift >=0.15 m, axis error <=0.65 rad and peak grip <=50 N. All other frozen gates apply.",
                observed_metrics=metrics,
                stop_reason=d["status"] + " / " + ("certified" if cert else "rejected"),
                evidence_paths=list(
                    map(
                        str,
                        [
                            p,
                            p.parent / "plan.json",
                            case / ("profile.json" if trash else "static_contact.json"),
                            e / "experiment.json",
                            *(
                                [case / "static_contact.json"]
                                if stereo or "treatment" in row
                                else []
                            ),
                        ],
                    )
                ),
                result="unknown"
                if bad
                else "success"
                if cert
                else "failure"
                if d["status"] == "complete"
                else "unknown",
                reflection=dict(
                    supported=conclusion,
                    uncertain="Isolated source, contact model and scene. No cross-object inference.",
                    rejected="Lift alone suffices for admission.",
                    next="Validate quaternion convention."
                    if bad
                    else "Check transfer on another source."
                    if cert
                    else "Inspect opposition, drift and peak collision per digit before varying control.",
                ),
                experience_status="rejected" if bad else "observed",
                applicability="Dex3 bin proxy only"
                if trash
                else str(row.get("source_key", "legacy 000")) + " / Dex3 pickup_table",
            )
            prior = ident


def append(exps):
    rows = [r for e in exps for r in records(e)]
    with (memory / "attempts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = memory / "attempts.jsonl"
        found = {
            json.loads(line).get("id") for line in path.read_text().splitlines() if line.strip()
        }
        with path.open("a") as f:
            for r in rows:
                if r["id"] not in found:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    found.add(r["id"])
    print(len(rows), "audited pickup attempts")


def lesson(key, text, scope, paths):
    with (memory / "lessons.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = memory / "lessons.json"
        db = read(target)
        if any(x.get("id") == key for x in db):
            return
        if not paths or not all(Path(p).is_file() for p in paths):
            raise ValueError(paths)
        db.append(
            dict(
                id=key,
                status="observed",
                lesson=text,
                scope=scope,
                evidence=[str(Path(p).resolve().relative_to(root)) for p in paths],
            )
        )
        with tempfile.NamedTemporaryFile("w", dir=memory, delete=False) as f:
            json.dump(db, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.chmod(f.name, target.stat().st_mode & 0o777)
        os.replace(f.name, target)


if __name__ == "__main__":
    append(sys.argv[1:])
