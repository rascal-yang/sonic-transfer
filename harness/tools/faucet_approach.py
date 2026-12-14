"""Paired repair of early table impacts. No token, hand or late reach modifications."""

from pathlib import Path
import json, shutil
import numpy as np
from clearance import vertical
from sonic_transfer.common import ROOT, sha, read, require
from sonic_transfer.source import model

BASE = ROOT / "experiments/2026-12/14/20261214_0831_humano_replay"
ASSETS = ("scene.xml", "reference.npz", "ik.json")


def parent(ep):
    return BASE / "cases" / f"simple_faucet-{ep}-balanced"


def witness(c):
    """A quality rejection confined to hand/table force before the wrist sweep."""
    hits = []
    for f in sorted(c.glob("try*/result.json")):
        a = read(f)
        if a["physical"] and a["flags"] == ["external_peak"] and not a["faucet_fidelity"]["flags"]:
            imp = a["peak_impacts"]["external"]
            if 65 <= imp["tick"] <= 155 and all(
                x.endswith("_link") and "_hand_" in x and y == "table" for x, y, _ in imp["pairs"]
            ):
                hits.append(f)
    require(hits, "no isolated early hand-table failure")
    return hits[0]


def adjusted(m, b, cm, closure):
    n = len(b) - 1
    require(
        cm in (3, 4, 5, 6, 7, 8) and 229 < 65 + closure - 95 and closure + 105 < n,
        "approach window",
    )
    z = cm / 100
    knots = [(0, 0), (19, 0), (57, z), (155, z), (229, 0), (n, 0)]
    out, diag = vertical(m, b, dict(left=knots, right=knots))
    require(
        np.array_equal(out[:20], b[:20])
        and np.array_equal(out[229:], b[229:])
        and np.array_equal(out[:, :22], b[:, :22]),
        "approach scope",
    )
    return out, json.loads(json.dumps(diag, default=lambda x: x.tolist()))


def build(out, ep, cm):
    c = parent(ep)
    proof = witness(c)
    row = read(c / "profile.json")
    for k in ASSETS:
        shutil.copyfile(c / k, out / k)
    with np.load(c / "input.npz") as z:
        b, diag = adjusted(model(out), z["body"], cm, row["closure"])
        row.update(approach_cm=cm, approach_dls=diag, approach_trigger=str(proof))
        row["reference"] += (
            f" Bilateral wrist +Z {cm} cm during approach only. Cubic offsets at 19/57/155/229. No inherited latent."
        )
        return row, z["initial"], b, z["hands"]


def match(folder, record, files):
    frozen = read(BASE / "hashes.json")
    audit = read(BASE / "execution_audit.json")
    prev = read(BASE / "experiment.json")
    require(
        audit["passed"]
        and all(sha(BASE / k) == v for k, v in read(BASE / "contract.sha256").items()),
        "approach baseline",
    )
    files.extend(
        BASE / k
        for k in ("experiment.json", "execution_audit.json", "contract.sha256", "hashes.json")
    )
    here = Path(__file__).resolve().parents[1]
    files.append(Path(__file__))
    require(
        all(record[k] == prev[k] for k in ("metrics", "runtime", "budget", "control"))
        and all(
            record["physics"][k] == prev["physics"][k]
            for k in (
                "pd_parameters",
                "acceptance_thresholds",
                "safety_gates",
                "action_permissions",
            )
        ),
        "approach controls",
    )
    for r in record["cases"]:
        c = parent(r["episode"])
        new = folder / "cases" / r["name"]
        trigger = witness(c)
        old = read(c / "profile.json")
        curr = read(new / "profile.json")
        require(
            audit["cases"][c.name] == read(c / "done.json")
            and not audit["cases"][c.name]["selected"]
            and str(trigger) == r["approach_trigger"]
            and all(
                old[k] == curr[k]
                for k in old
                if k not in ("name", "body_sha", "reference", "planning_s")
            ),
            "approach pairing",
        )
        files.extend([c / "done.json", trigger])
        for f in (
            BASE / "physics.json",
            Path(r["raw"]),
            *(c / k for k in (*ASSETS, "profile.json", "input.npz")),
            *(
                here / k
                for k in (
                    "clearance.py",
                    "dynamics.py",
                    "simple_turn.py",
                    "gates.py",
                    "tools/precision.py",
                )
            ),
        ):
            require(sha(f) == frozen[str(f)], "approach drift " + str(f))
            files.append(f)
        require(
            all(sha(new / k) == sha(c / k) for k in ASSETS)
            and read(folder / "physics.json")[new.name] == read(BASE / "physics.json")[c.name],
            "approach scene",
        )
        with np.load(c / "input.npz") as a, np.load(new / "input.npz") as b:
            plan, diag = adjusted(model(c), a["body"], r["approach_cm"], old["closure"])
            require(
                diag == curr["approach_dls"]
                and np.array_equal(plan, b["body"])
                and all(np.array_equal(a[k], b[k]) for k in ("hands", "initial")),
                "approach commands",
            )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Raise both wrist references during the early approach to avoid hand-table impact and preserve later lever actuation.",
        planned_changes=[
            "Only approach_cm, a bilateral wrist +Z reference via offline DLS with knots 19/57/155/229. No change after 229 or to hand commands, sweep, scene, physical or motion acceptance. Regenerate mode0. Reproject G XY once from the new direct execution. No source token access."
        ],
    )
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Also bilateral offline DLS during early approach only."
    )
    record["metrics"]["approach"] = (
        "Offline residuals in approach_dls. Compare external peak force N and body pair, grip force and measured source fidelity. Report changed projected XY."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.faucet_approach.adjusted, clearance.vertical. Existing pose reference and hands only. No prompt or old tokens."
    )


TUCK_BASE = BASE.with_name("20261214_0837_humano_replay")


def retract(m, b, rad):
    from clearance import profile

    require(rad in (0.16, 0.20, 0.24, 0.28, 0.32), "preparation amplitude")
    delta = profile(len(b), [(0, 0), (10, 0), (33, rad), (47, rad), (65, 0), (len(b) - 1, 0)])[
        :, None
    ]
    out = b.copy()
    out[:, [22, 29]] += delta
    out[:, [25, 32]] -= delta
    for j, joint in (
        (22, "left_shoulder_pitch"),
        (29, "right_shoulder_pitch"),
        (25, "left_elbow"),
        (32, "right_elbow"),
    ):
        lo, hi = m.joint(joint + "_joint").range
        require(out[:65, j].min() >= lo and out[:65, j].max() <= hi, "shoulder or elbow range")
    require(np.array_equal(out[65:], b[65:]) and np.array_equal(out[:11], b[:11]), "prep only")
    return out


def tuck(out, ep, hundredths):
    c = TUCK_BASE / "cases" / f"simple_faucet-{ep}-raise4"
    r = read(c / "profile.json")
    for k in ASSETS:
        shutil.copyfile(c / k, out / k)
    with np.load(c / "input.npz") as z:
        r["tuck_rad"] = hundredths / 100
        r["reference"] += (
            f" Shoulder pitch +{hundredths / 100} rad and equal elbow flexion only in preparation."
        )
        return r, z["initial"], retract(model(out), z["body"], r["tuck_rad"]), z["hands"]


OUT_BASE = BASE.with_name("20261214_0842_humano_replay")


def outward_roll(m, b, rad):
    from clearance import profile

    require(rad in (0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30), "roll amplitude")
    out = b.copy()
    out[:, 30] -= profile(len(b), [(0, 0), (10, 0), (33, rad), (72, rad), (99, 0), (len(b) - 1, 0)])
    lo, hi = m.joint("right_shoulder_roll_joint").range
    require(
        out[:99, 30].min() >= lo and out[:99, 30].max() <= hi and np.array_equal(out[99:], b[99:]),
        "roll range",
    )
    return out


def outward(out, ep, hundredths):
    c = OUT_BASE / "cases" / f"simple_faucet-{ep}-tuck28"
    r = read(c / "profile.json")
    for k in ASSETS:
        shutil.copyfile(c / k, out / k)
    with np.load(c / "input.npz") as z:
        r["outward_rad"] = hundredths / 100
        r["reference"] += (
            f" Early right shoulder roll -{hundredths / 100} rad for lateral clearance."
        )
        return r, z["initial"], outward_roll(model(out), z["body"], r["outward_rad"]), z["hands"]


def match_tuck(folder, record, files):
    outward = "outward_rad" in record["cases"][0]
    require(all(("outward_rad" in r) == outward for r in record["cases"]), "mixed repairs")
    base, suffix, adjust, field = (
        (OUT_BASE, "tuck28", outward_roll, "outward_rad")
        if outward
        else (TUCK_BASE, "raise4", retract, "tuck_rad")
    )
    audit = read(base / "execution_audit.json")
    prior = read(base / "experiment.json")
    frozen = read(base / "hashes.json")
    require(
        audit["passed"]
        and all(sha(base / k) == v for k, v in read(base / "contract.sha256").items()),
        "tuck parent",
    )
    files.extend(
        base / k
        for k in ("experiment.json", "execution_audit.json", "contract.sha256", "hashes.json")
    )
    files.append(Path(__file__))
    for r in record["cases"]:
        c = base / "cases" / f"simple_faucet-{r['episode']}-{suffix}"
        new = folder / "cases" / r["name"]
        a = read(c / "try02/result.json")
        if outward:
            require(
                a["first_touch"] < 65
                and a["native_end"]
                and not a["physical"]
                and a["lever"]["passed"]
                and a["quality"]
                and not a["faucet_fidelity"]["flags"],
                "early fixture",
            )
        else:
            require(
                a["physical"]
                and a["flags"] == ["external_peak"]
                and not a["faucet_fidelity"]["flags"]
                and a["peak_impacts"]["external"]["tick"] < 65
                and all(y == "table" for x, y, z in a["peak_impacts"]["external"]["pairs"]),
                "table failure",
            )
        require(
            audit["cases"][c.name] == read(c / "done.json")
            and not audit["cases"][c.name]["selected"],
            "prep failure",
        )
        files.extend([c / "done.json", c / "try02/result.json", c / "try02/plan.json"])
        for f in (
            base / "physics.json",
            Path(r["raw"]),
            *(c / k for k in (*ASSETS, "input.npz", "profile.json")),
            *(
                Path(__file__).parents[1] / k
                for k in (
                    "clearance.py",
                    "dynamics.py",
                    "simple_turn.py",
                    "gates.py",
                    "tools/precision.py",
                )
            ),
        ):
            require(sha(f) == frozen[str(f)], "prep parent " + str(f))
            files.append(f)
        old = read(c / "profile.json")
        curr = read(new / "profile.json")
        require(
            all(
                curr[k] == v
                for k, v in old.items()
                if k not in ("body_sha", "reference", "name", "planning_s")
            )
            and all(sha(new / k) == sha(c / k) for k in ASSETS)
            and read(folder / "physics.json")[new.name] == read(base / "physics.json")[c.name],
            "tuck scope",
        )
        with np.load(c / "input.npz") as z, np.load(new / "input.npz") as actual:
            require(
                np.array_equal(actual["body"], adjust(model(c), z["body"], r[field]))
                and all(np.array_equal(z[k], actual[k]) for k in ("hands", "initial")),
                "tuck plans",
            )
    for k in ("runtime", "budget"):
        require(prior[k] == record[k], "setup")
    for k in ("acceptance_thresholds", "pd_parameters", "safety_gates", "action_permissions"):
        require(prior["physics"][k] == record["physics"][k], "physics")
    record["metrics"]["approach"] = prior["metrics"]["approach"]
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Also bilateral offline DLS during early approach only."
    )
    if outward:
        record["control"]["stage_interfaces"][0]["target_source"] += (
            " Preparation adds a symmetric shoulder pitch/negative elbow pulse."
        )
        require(
            prior["control"] == record["control"] and prior["metrics"] == record["metrics"],
            "roll setup",
        )
        record["control"]["stage_interfaces"][0]["target_source"] += (
            " Early right shoulder roll clearance."
        )
        record["purpose"].update(
            baseline_paths=[str(base)],
            hypothesis="Early lateral right hand clearance may prevent premature fixture contact without disturbing lever actuation.",
            planned_changes=[
                "Right shoulder roll only. Subtract outward_rad with cubic knots 10/33/72/99. Preserve all other targets, hands, physics, acceptance, budget and G. Full new mode0 encoding and G projection without source tokens."
            ],
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "tools.faucet_approach.outward_roll on tuck28 pose. No token reuse or prompt."
        )
        return
    require(
        prior["control"] == record["control"] and prior["metrics"] == record["metrics"], "setup"
    )
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Preparation adds a symmetric shoulder pitch/negative elbow pulse."
    )
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis="Delay fingertip passage past the table edge while preserving the full source-time reference.",
        planned_changes=[
            "Only tuck_rad. Add +amplitude shoulder pitch with equal opposite elbow angle, bilateral, cubic knots 10/33/47/65. Retain raise4. At and after tick 65 identical pose targets. No other change to controller, hand, reset, task, fidelity, budget or projection. Re-encode from true initial with fresh G XY. No source tokens."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.faucet_approach.tuck and retract. No old tokens. No prompt."
    )
