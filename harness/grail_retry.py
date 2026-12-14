"""Paired recovery from a completed GRAIL pickup. Keep source and object pose convention."""

import numpy as np
from sonic_transfer.common import ROOT, read, require, sha
from external import transfer

DAY = ROOT / "experiments/2026-12/13"
PARENTS = {"alcohol_0__002": "2037", "bottled_water_1__000": "2042"}


def previous(key):
    return DAY / f"20261213_{PARENTS[key]}_humano_replay" / "cases" / ("grail_" + key)


FINE = ROOT / "experiments/2026-12/14/20261214_0340_humano_replay/cases/grail_alcohol_0__002-fine"


def sweep(p):
    coords = np.asarray(read(p / "placement.json")["offsets"])
    trials = [read(p / f"try{k:02}/result.json") for k in range(len(coords))]
    eligible = [
        (a["metrics"]["grip_peak"], i)
        for i, a in enumerate(trials)
        if a["physical"] and a["flags"] == ["grip_peak"]
    ]
    require(eligible, "no grip-only anchor")
    _, i = min(eligible)
    if p == FINE:
        # Follow the observed change in peak force between two successful grasps, in millimeters.
        original = previous(read(p / "profile.json")["source_key"])
        anchor = read(original / "placement.json")["offsets"][sweep(original)["anchor"]]
        axis = coords[i] - anchor
        require(np.linalg.norm(axis) > 0.001, "no force descent")
        axis = axis / np.linalg.norm(axis)
        normal = np.array([-axis[1], axis[0]])
        known = np.vstack((coords, read(original / "placement.json")["offsets"]))
        sites = []
        for dx, dy in [
            (2, 0),
            (1, 0),
            (3, 0),
            (2, -1),
            (2, 1),
            (3, -1),
            (3, 1),
            (4, 0),
            (1, -1),
            (1, 1),
            (4, -1),
            (4, 1),
            (5, 0),
        ]:
            x = coords[i] + 0.001 * (dx * axis + dy * normal)
            require(np.linalg.norm(known - x, axis=1).min() > 1e-6, "duplicate position")
            sites.append(x.tolist())
        return dict(anchor=i, sites=sites)
    # Interleave transverse perturbations and movement towards the projected hand center.
    sites = []
    for mm in [
        (0, -2),
        (-2, 0),
        (2, 0),
        (0, 2),
        (-2, -2),
        (2, -2),
        (-2, 2),
        (2, 2),
        (0, -4),
        (-4, 0),
        (4, 0),
        (0, 4),
        (0, 10),
    ]:
        x = coords[i] + 0.001 * np.array(mm)
        require(np.linalg.norm(coords - x, axis=1).min() > 1e-6, "duplicate position")
        sites.append(x.tolist())
    return dict(anchor=i, sites=sites)


def build(out, key, cm, follow=False):
    prior = FINE if follow else previous(key)
    row, q, b, h = transfer(out, "grail_gain75", key, cm / 100)
    row.update(grail_parent=str(prior), retry_cm=cm)
    if not cm:
        row["grip_search"] = sweep(prior)
    return row, q, b, h


WATER = (
    ROOT
    / "experiments/2026-12/14/20261214_0341_humano_replay/cases/grail_bottled_water_1__000-away06"
)


def intervene(body, hands, row):
    from sonic_transfer.common import BODY
    from clearance import profile

    if "bend" in row:
        i = 7 + BODY.index("right_elbow_joint")
        a = row["bend"]
        require(a in (60, 80, 100, 120) and row["start_y"] == 0.06, "bend protocol")
        body[:, i] -= profile(
            len(body),
            [(0, 0), (10, 0), (34, a * 0.01), (45, a * 0.01), (65, 0), (len(body) - 1, 0)],
        )
        require(body[:, i].min() > -1.0472 and body[:, i].max() < 2.0944, "elbow range")
    else:
        width = row["ramp_ticks"]
        require(width in (16, 20, 24, 28) and not row["start_y"], "ramp protocol")
        phase = np.clip((np.arange(len(hands)) - 65 - row["closure"]) / width + 0.5, 0, 1)
        hands[:, 7:] = hands[-1, 7:].copy() * ((3 - 2 * phase) * phase**2)[:, None]


def control(out, key, kind, amount):
    bend = kind == "bend"
    require(key == ("bottled_water_1__000" if bend else "alcohol_0__002"), "source intervention")
    cm = 6 if bend else 0
    prior = WATER if bend else previous(key)
    row, q, b, h = transfer(out, "grail_gain75", key, cm / 100)
    row.update(grail_parent=str(prior), retry_cm=cm, change=kind)
    if bend:
        row.update(bend=amount)
        row["reference"] += (
            f". Only right elbow preparation reference: subtract {amount * 0.01:.2f} rad cubic 10..34, hold to 45, restore by tick 65."
        )
        row["prediction"] = (
            "Lifting the right fingers above the table edge during preparation may avoid collision. Match the original source window and inspect all force and motion gates."
        )
    else:
        row["ramp_ticks"] = amount
        row["reference"] += (
            f". Right closure width {amount} ticks at the same event midpoint. Same endpoints."
        )
        row["prediction"] = (
            "A slower cubic closure may reduce the initial thumb to middle finger impulse without losing the bottle. Check orientation and terminal hold."
        )
    intervene(b, h, row)
    return row, q, b, h


def verify(folder, record, files):
    rows = record["cases"]
    require(
        len({r["grail_parent"] for r in rows}) == 1
        and len({bool(r["retry_cm"]) for r in rows}) == 1,
        "mixed retry",
    )
    p = FINE if rows[0]["grail_parent"] == str(FINE) else previous(rows[0]["source_key"])
    change_kind = rows[0].get("change")
    require(all(r.get("change") == change_kind for r in rows), "intervention group")
    if change_kind == "bend":
        p = WATER
    base = p.parents[1]
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "pickup contract")
    old = read(base / "experiment.json")
    prior = read(p / "profile.json")
    hashes = read(base / "hashes.json")
    audit = read(base / "execution_audit.json")
    done = read(p / "done.json")
    files.extend(
        base / k
        for k in (
            "experiment.json",
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
            "runtime.json",
        )
    )
    files.extend([p / "done.json", p / "placement.json"])
    for f in [
        base / "physics.json",
        *[p / k for k in ("profile.json", "scene.xml", "input.npz", "reference.npz")],
    ]:
        require(sha(f) == hashes[str(f)], "pickup archive drift")
        files.append(f)
    require(
        audit["passed"]
        and done == audit["cases"][p.name]
        and done["attempts"] == 14
        and not done["selected"]
        and all(old[k] == record[k] for k in ("control", "budget", "runtime"))
        and all(
            old["physics"][k] == record["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "pickup baseline",
    )
    orig = read(p / "try00/result.json")
    for i, offset in enumerate(read(p / "placement.json")["offsets"]):
        t = p / f"try{i:02}"
        a = read(t / "result.json")
        files.extend([t / "plan.json", t / "result.json"])
        require(
            a["status"] == "complete"
            and all(a[k] == orig[k] for k in ("token_sha", "hand_sha"))
            and read(t / "plan.json")["offset"] == offset,
            "pickup trial drift",
        )
    for r in rows:
        cur = folder / "cases" / r["name"]
        cm = r["retry_cm"]
        require(
            r["start_y"] == cm / 100
            and r["grail_parent"] == str(p)
            and all(
                r[k] == prior[k]
                for k in (
                    "source",
                    "source_key",
                    "closure",
                    "closure_gain",
                    "ticks",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                    "raw_sha",
                    "raw_long_axis",
                    "target",
                    "lane",
                )
            ),
            "pickup settings",
        )
        require(
            sha(cur / "scene.xml") == sha(p / "scene.xml")
            and read(folder / "physics.json")[cur.name] == read(base / "physics.json")[p.name],
            "scene",
        )
        for name in ("reference.npz", "input.npz"):
            with np.load(p / name) as z, np.load(cur / name) as new:
                expected = dict(z)
                if name == "input.npz":
                    if change_kind:
                        require(
                            (
                                prior.get("start_y") == r["start_y"]
                                or (
                                    "start_y" not in prior
                                    and base.name == "20261213_2037_humano_replay"
                                    and r["start_y"] == 0
                                    and np.array_equal(z["initial"], new["initial"])
                                    and np.array_equal(z["body"], new["body"])
                                )
                            )
                            and prior["ramp_ticks"] == 12,
                            "control baseline",
                        )
                        intervene(expected["body"], expected["hands"], r)
                    else:
                        expected["initial"][1] += cm / 100
                        expected["body"][:, 1] += cm / 100
                require(
                    z.files == new.files and all(np.array_equal(expected[k], new[k]) for k in z),
                    "matched pickup commands",
                )
        if change_kind != "ramp":
            require(
                prior["ramp_ticks"] == r["ramp_ticks"] and prior["hand_sha"] == r["hand_sha"],
                "finger preservation",
            )
        if change_kind == "bend":
            ext = orig["peak_impacts"]["external"]
            require(
                ext["tick"] < 65 and ext["pairs"][0][1] == "table", "missing preparation strike"
            )
        elif change_kind == "ramp":
            require(
                r["body_sha"] == prior["body_sha"] and r["hand_sha"] != prior["hand_sha"],
                "ramp scope",
            )
        elif not cm:
            require(r["grip_search"] == sweep(p), "pickup sweep")
        else:
            require(
                "external_peak" in orig["flags"] and "self_peak" in orig["flags"],
                "no geometry trigger",
            )
    if p == FINE:
        orig_case = previous(prior["source_key"])
        files.extend([orig_case / "placement.json", *orig_case.glob("try*/result.json")])
        require(
            sweep(orig_case) == prior["grip_search"]
            and read(orig_case / "try00/result.json")["integration_sha"] == orig["integration_sha"],
            "upstream pickup",
        )
    change = (
        "Only translate the initial robot and root target Y by retry_cm. Exact same closure and physical scene, reproject G after each new direct motion. Peak contact diagnostics added."
        if rows[0]["retry_cm"]
        else "Only extend bottle XY search in mm around least excessive grasp force among physical near misses. Require direct reconstruction before reuse. No support or orientation changes. Extra budget, no comparative efficiency claim."
    )
    if change_kind == "bend":
        change = "Only right elbow reference during the 65-tick preparation with cubic knots 10,34,45,65. Start Y +6 cm as in 0341. Original pose and both hands during source window. Reproject G with each new motion, same physical and motion gates."
    elif change_kind == "ramp":
        change = "Only duration of right finger cubic closure in ticks. Original event midpoint, same .75 endpoints and body. Each new control uses its own direct and projected G sites, no inference of fixed-site effects."
    record["purpose"].update(
        baseline_paths=[str(base)], hypothesis=rows[0]["prediction"], planned_changes=[change]
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_retry with external.transfer, no prompt. No IK, source post-RL pose and author hand event primitives."
    )


def sites(row, actual, choices):
    p = FINE if row["grail_parent"] == str(FINE) else previous(row["source_key"])
    orig = read(p / "try00/result.json")
    require(
        all(
            orig[k] == actual[k]
            for k in (
                "token_sha",
                "hand_sha",
                "initial_sha",
                "integration_sha",
                "velocity_sha",
                "trace_sha",
                "force_sha",
                "motor_sha",
                "steps",
                "deformation",
                "flags",
            )
        ),
        "direct drift",
    )
    original = previous(row["source_key"])
    require(
        np.array_equal(choices, read(original / "placement.json")["offsets"][1:])
        and row["grip_search"] == sweep(p),
        "G projection",
    )
    return row["grip_search"]["sites"]
