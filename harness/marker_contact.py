"""Use measured contact points on successful distal links to align a new initial pen XY."""

from pathlib import Path
import numpy as np
import mujoco as mj
from marker_height import DAY, gentle_seed
from sonic_transfer.common import read, require, digest, sha, save
from sonic_transfer.source import model
import json, shutil

SEEDS = (gentle_seed / "try00", DAY / "20261214_0113_humano_replay/cases/dojo_O03-9-impact9/try01")
BASES = {
    "gentle-surface": DAY / "20261214_0729_humano_replay",
    "depth75-surface": DAY / "20261214_0728_humano_replay",
    "approach100-surface": DAY / "20261214_0728_humano_replay_02",
    "depth75": DAY / "20261214_0726_humano_replay",
    "approach100": DAY / "20261214_0726_humano_replay_02",
    "gentle": DAY / "20261214_0318_humano_replay",
}


def template(path):
    c = path.parent
    m = model(c)
    d = mj.MjData(m)
    start = read(c / "profile.json")["closure"] + 65
    with np.load(path / "frames.npz") as z:
        x = z["qpos"]
    cert = read(path / "replay.json")
    require(
        cert["certified"]
        and cert["exact"]
        and all(cert["matched"].values())
        and digest(x) == cert["trace_sha"],
        "marker template trace",
    )
    i = m.joint("O11_free").qposadr[0]
    xy = x[0, i : i + 2]
    rows = []
    counts = {}
    for t in range(-8, 56):
        d.qpos[:] = x[start + t]
        mj.mj_fwdPosition(m, d)
        by = {}
        for ct in d.contact:
            if ct.dist > 0:
                continue
            u, v = m.geom_bodyid[ct.geom]
            if m.body(v).name == "O11":
                u, v = v, u
            name = m.body(v).name
            if m.body(u).name == "O11" and name.startswith("right_hand_"):
                by.setdefault(name, []).append(ct.pos.copy())
        for name, pts in by.items():
            if counts.get(name, 0) >= 12:
                continue
            counts[name] = counts.get(name, 0) + 1
            pos = np.mean(pts, axis=0)
            j = m.body(name).id
            local = d.xmat[j].reshape(3, 3).T @ (pos - d.xpos[j])
            rows.append(dict(tick=t, link=name, local=local, point=pos))
    require(
        any("thumb" in k for k in counts) and any("index" in k or "middle" in k for k in counts),
        "no opposed digits",
    )
    return dict(seed=c.name, initial_xy=xy, points=rows)


def fit(m, x, k, tmpl):
    d = mj.MjData(m)
    residuals = {}
    for point in tmpl["points"]:
        t = point["tick"]
        name = point["link"]
        j = m.body(name).id
        d.qpos[:] = x[k + t]
        mj.mj_kinematics(m, d)
        pos = d.xpos[j] + d.xmat[j].reshape(3, 3) @ point["local"]
        residuals.setdefault(name, []).append(pos - point["point"])
    finger = np.array([np.median(a, axis=0) for a in residuals.values()])
    shift = finger.mean(axis=0)
    xyz = np.vstack(list(residuals.values()))
    center = tmpl["initial_xy"] + shift[:2]
    err = xyz.copy()
    err[:, :2] -= shift[:2]
    return dict(
        seed=tmpl["seed"],
        xy=center,
        rms_m=float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        delta_z_m=float(shift[2]),
        link_offsets_m=dict(zip(residuals, finger)),
    )


def sites(fits, origin):
    offsets = []
    for dx, dy in [
        (0, 0),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
        (2, 0),
        (-2, 0),
        (0, 2),
        (0, -2),
    ]:
        for f in sorted(fits, key=lambda x: x["rms_m"]):
            xy = np.asarray(f["xy"]) - origin + 0.01 * np.array([dx, dy])
            if all(np.linalg.norm(v - xy) > 1e-8 for v in offsets):
                offsets.append(xy)
                if len(offsets) == 13:
                    return np.asarray(offsets).tolist()
    raise ValueError("missing sites")


def fine(p, mm):
    trials = [(f.parent, read(f)) for f in sorted(p.glob("try*/result.json"))]
    valid = [
        (path, a)
        for path, a in trials
        if a["quality"] and a["held_frames"] >= 25 and not a["accepted"]
    ]
    require(valid and mm in (1, 2, 4), "need sustained unaccepted lift")
    path, a = max(
        valid, key=lambda v: (v[1]["contact_tail"], v[1]["held_frames"], v[1]["max_clearance"])
    )
    origin = read(path / "plan.json")["offset"]
    delta = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
        (-2, 0),
        (2, 0),
        (0, -2),
        (0, 2),
        (-2, 1),
    ]
    offsets = np.asarray(origin) + mm * 0.001 * np.array(delta)
    prior = np.array(read(p / "placement.json")["offsets"])
    require(np.min(np.linalg.norm(offsets[:, None] - prior, axis=2)) > 1e-8, "repeat XY")
    return dict(parent=path.name, center=origin, offsets=offsets.tolist(), mm=mm)


def deepen(p, gain):
    from marker_height import adjust

    fit = min(read(p / "contact_fit.json")["fits"], key=lambda f: f["rms_m"])
    k = read(p / "profile.json")["closure"] + 65
    require(gain in (50, 75, 100) and fit["delta_z_m"] > 0.003, "requires observed high contact")
    plan = dict(
        ticks=[k + 1, k + 24, k + 40, k + 68],
        shift_m=-fit["delta_z_m"] * gain * 0.01,
        gain=gain,
        seed=fit["seed"],
    )
    with np.load(p / "input.npz") as z:
        b, diag = adjust(model(p), z["body"], plan)
    return plan, b, diag


def follow(out, ep, variant, kind, amount):
    r, q, b, h = build(out, ep, variant)
    p = Path(r["contact_parent"])
    if kind == "fine":
        r["fine_xy"] = fine(p, amount)
        r["prediction"] = (
            "Small XY changes around the best partial lift may maintain contact at the end."
        )
    else:
        require(kind == "late", "unknown recovery")
        r["late_z"], b, r["late_ik"] = deepen(p, amount)
        r["prediction"] = (
            "Correct the measured positive contact height mismatch around actual finger contact."
        )
    r["reference"] += " " + r["prediction"]
    return r, q, b, h


def project(case, m, row, x, result):
    p = Path(row["contact_parent"])
    direct = read(p / "try00/result.json")
    require(
        "late_z" in row
        or all(
            result[k] == direct[k]
            for k in (
                "initial_sha",
                "integration_sha",
                "trace_sha",
                "token_sha",
                "hand_sha",
                "motor_sha",
                "force_sha",
                "steps",
            )
        ),
        "different direct tape",
    )
    fits = [fit(m, x, 65 + row["closure"], template(path)) for path in SEEDS]
    offsets = sites(fits, np.array(row["object_start"][:2]))
    if "fine_xy" in row:
        require(
            np.array_equal(offsets, read(p / "contact_fit.json")["offsets"]), "projection drift"
        )
        offsets = row["fine_xy"]["offsets"]
    save(case / "contact_fit.json", dict(fits=fits, offsets=offsets, trace=result["trace_sha"]))
    return offsets


def build(out, ep, variant):
    p = BASES[variant] / "cases" / f"dojo_O03-{ep}-{variant}"
    old = read(p / "profile.json")
    require(not read(p / "done.json")["selected"] and old["task"] == "marker", "failed marker only")
    for f in ("scene.xml", "reference.npz"):
        shutil.copyfile(p / f, out / f)
    old.update(
        contact_parent=str(p),
        prediction="Registration of thumb and finger surface contact at observed grasp time will improve opposed marker pickup.",
    )
    old["reference"] += (
        " Same frozen offline body and hand plan. Fit O03-7 and O03-9 contact points by local finger frame after executing new direct mode0."
    )
    with np.load(p / "input.npz") as z:
        return old, z["initial"], z["body"], z["hands"]


def check(folder, record, files):
    rows = record["cases"]
    roots = {Path(r["contact_parent"]).parents[1] for r in rows}
    require(len(roots) == 1, "separate placement baseline")
    root = roots.pop()
    old = read(root / "experiment.json")
    require(
        old["runtime"] == record["runtime"]
        and old["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and old["budget"] == record["budget"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and old["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())),
        "setup drift",
    )
    for b in [root, *(t.parents[2] for t in SEEDS)]:
        require(
            read(b / "execution_audit.json")["passed"]
            and all(sha(b / k) == v for k, v in read(b / "contract.sha256").items()),
            "prior contract",
        )
        files.extend(
            b / k
            for k in ("experiment.json", "contract.sha256", "execution_audit.json", "hashes.json")
        )
    for t in SEEDS:
        template(t)
        pins = read(t.parents[2] / "hashes.json")
        for f in [t.parent / "scene.xml", t.parent / "profile.json"]:
            require(sha(f) == pins[str(f)], "template input drift")
            files.append(f)
        files.extend([t / "replay.json", t / "frames.npz"])
    pins = read(root / "hashes.json")
    for r in rows:
        p = Path(r["contact_parent"])
        c = folder / "cases" / r["name"]
        for f in [
            root / "physics.json",
            *(p / k for k in ("scene.xml", "reference.npz", "profile.json", "input.npz")),
        ]:
            require(sha(f) == pins[str(f)], "prior input drift")
            files.append(f)
        previous = read(p / "profile.json")
        actual = read(c / "profile.json")
        require(
            all(
                v == actual[k]
                for k, v in previous.items()
                if k not in ("reference", "prediction", "name", "planning_s", "contact_parent")
                and not (k == "body_sha" and "late_z" in r)
            )
            and read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name]
            and all(sha(c / k) == sha(p / k) for k in ("scene.xml", "reference.npz"))
            and read(root / "execution_audit.json")["cases"][p.name] == read(p / "done.json"),
            "not paired",
        )
        files.extend([p / "done.json", p / "placement.json", p / "try00/result.json"])
    record["control"] = old["control"]
    record["metrics"] = old["metrics"]
    record["purpose"].update(
        baseline_paths=[str(root)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            "Only change G marker XY proposals. Recreate and verify the prior failed direct tape from its exact pose plan, no latent inheritance. Transfer first 12 measured contact ticks per link within [-8,55] from closure using certified O03 7 and 9 local contact points. Average per-link median shifts relative to seed initial XY, rank templates by residual RMS, alternate centers then 1 cm neighbors. Same Z, orientation, PD, task and motion checks. Additional 13-site search, no sample-efficiency comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "marker_contact.py. Offline pose plan, no inherited token, fixed hand and new mode0 tape across placements."
    )

    if any("fine_xy" in r for r in rows):
        require(all("fine_xy" in r and "late_z" not in r for r in rows), "fine only")
        for r in rows:
            p = Path(r["contact_parent"])
            require(fine(p, r["fine_xy"]["mm"]) == r["fine_xy"], "offset drift")
            files.extend(
                [p / "contact_fit.json", *p.glob("try*/result.json"), *p.glob("try*/plan.json")]
            )
        record["purpose"]["planned_changes"] = [
            "Only refine marker XY at fine_xy.mm millimeter intervals around the best held but failed position. Keep identical 7/9 projection, verify direct tape, try 13 new positions with unchanged marker Z, orientation, physics, timing and gates. Additional search budget."
        ]
    if any("late_z" in r for r in rows):
        require(
            all("late_z" in r for r in rows) and len({r["late_z"]["gain"] for r in rows}) == 1,
            "late Z only",
        )
        for r in rows:
            p = Path(r["contact_parent"])
            files.append(p / "contact_fit.json")
            plan, b, _ = deepen(p, r["late_z"]["gain"])
            require(
                plan == r["late_z"]
                and digest(b) == r["body_sha"] != read(p / "profile.json")["body_sha"],
                "late pulse drift",
            )
        record["purpose"]["planned_changes"] = [
            "Only offline right wrist IK vertical correction on previous reference. Smooth correction cue+1 to +68, plateau +24..40, using measured delta Z of best surface fit multiplied by declared late_z.gain percent. Same hands and physical gates. Re-encode full trajectory, same two-template G XY placement from newly measured states, no source latent."
        ]
