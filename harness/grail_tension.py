"""Test late closure strength separately from the initial grasp transient."""

import json
import shutil
from pathlib import Path
import numpy as np
from grail_contact import DAY, seed, template, fit, sites
from sonic_transfer.common import digest, read, require, save, sha

GRASP = DAY / "20261214_0353_humano_replay"
SURFACE = DAY / "20261214_0746_humano_replay"


def parent(key):
    require(Path(key).name == key and key, "invalid source key")
    code = {"beer_6__002": "out32", "alcohol_7__005": "out24"}.get(key)
    root = GRASP if code else SURFACE
    p = root / "cases" / f"grail_{key}-{code or 'surface'}"
    require(p.is_dir(), "missing parent")
    return p


def modify(h, cue, gain):
    require(gain in (82, 90) and 0 < cue < len(h) - 46 and h.shape[1] == 14, "invalid grip")
    t = np.clip((np.arange(len(h)) - cue - 16) / 30, 0.0, 1.0)
    out = h.copy()
    out[:, 7:] *= (1 + (gain / 75 - 1) * t * t * (3 - 2 * t))[:, None]
    require(
        np.array_equal(h[: cue + 17], out[: cue + 17])
        and np.array_equal(h[:, :7], out[:, :7])
        and np.max(abs(out[:, 7:] - h[:, 7:])) <= 0.226,
        "hand range",
    )
    return out


def spread(h, cue, width):
    """Stretch only the closing ramp, preserving its midpoint and endpoints."""
    require(
        width in (16, 20, 24, 28) and 14 < cue < len(h) - 15 and h.shape[1] == 14, "invalid ramp"
    )
    out = h.copy()
    u = np.clip((np.arange(len(h)) - cue) / width + 0.5, 0.0, 1.0)
    out[:, 7:] = h[-1, 7:] * ((3 - 2 * u) * u**2)[:, None]
    half = width // 2
    require(
        np.array_equal(out[: cue - half + 1], h[: cue - half + 1])
        and np.array_equal(out[cue + half :], h[cue + half :])
        and np.allclose(out[cue], h[cue], atol=1e-12, rtol=0),
        "unexpected closure or release",
    )
    return out


def commands(h, row):
    cue = 65 + row["closure"]
    if row["ramp_ticks"] != 12:
        require(row["late_gain_pct"] == 75, "mixed interventions")
        return spread(h, cue, row["ramp_ticks"])
    return modify(h, cue, row["late_gain_pct"])


def build(out, key, gain, width=12):
    p = parent(key)
    r = read(p / "profile.json")
    require(
        r["source_key"] == key
        and r["closure_gain"] == 0.75
        and r["ramp_ticks"] == 12
        and r["side"] == 1,
        "baseline grip",
    )
    for f in ("scene.xml", "reference.npz"):
        shutil.copyfile(p / f, out / f)
    r.update(
        tension_parent=str(p),
        late_gain_pct=gain,
        prediction="Smooth extra closure after contact may arrest bottle slip without amplifying the initial impact.",
    )
    r["reference"] += (
        f" Right hand gain .75 until closure+16, cubic smoothstep to {gain / 100} at +46 through end."
    )
    if width != 12:
        r["ramp_ticks"] = width
        r["prediction"] = (
            "Reduce the initial thumb and finger peak by stretching only the right closing ramp."
        )
        r["reference"] = read(p / "profile.json")["reference"].replace(
            "12 tick width", f"{width} tick width"
        )
        r["reference"] += (
            f" Only closure duration changes from 12 to {width} ticks, same midpoint and .75 gain."
        )
    with np.load(p / "input.npz") as z:
        return r, z["initial"], z["body"], commands(z["hands"], r)


def project(case, m, row, x, result, choices):
    p = Path(row["tension_parent"])
    if "surface_seed" in row:
        tmpl = template(seed(row["source_key"]))
        fits = [fit(m, x, 65 + row["closure"], tmpl)]
        choices = sites(fits, np.array(row["object_start"][:2]))
        save(
            case / "contact_fit.json",
            dict(template=tmpl, fits=fits, offsets=choices, trace=result["trace_sha"]),
        )
    prior = read(p / "placement.json")["offsets"][1:]
    require(len(choices) == 13 and len(prior) == 13, "placement count")
    save(
        case / "placement_diff.json",
        dict(
            unchanged=np.array_equal(prior, choices),
            max_delta_m=float(np.linalg.norm(np.asarray(choices) - prior, axis=1).max()),
            parent=str(p),
        ),
    )
    return choices


def freeze(folder, record, files):
    rows = record["cases"]
    roots = {parent(r["source_key"]).parents[1] for r in rows}
    require(
        len(roots) == 1 and len({(r["late_gain_pct"], r["ramp_ticks"]) for r in rows}) == 1,
        "different grip arms",
    )
    root = roots.pop()
    old = read(root / "experiment.json")
    pins = read(root / "hashes.json")
    audit = read(root / "execution_audit.json")
    canonical = json.loads(json.dumps(record["physics"], default=lambda x: x.tolist()))
    require(
        audit["passed"]
        and all(sha(root / k) == v for k, v in read(root / "contract.sha256").items())
        and all(old[k] == record[k] for k in ("runtime", "budget"))
        and old["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and all(
            old["physics"][k] == canonical[k]
            for k in (
                "pd_parameters",
                "safety_gates",
                "action_permissions",
                "acceptance_thresholds",
            )
        ),
        "control or runtime drift",
    )
    files.extend(
        root / k
        for k in (
            "experiment.json",
            "contract.sha256",
            "execution_audit.json",
            "hashes.json",
            "runtime.json",
        )
    )
    for r in rows:
        p = parent(r["source_key"])
        c = folder / "cases" / r["name"]
        for f in [
            root / "physics.json",
            *(p / k for k in ("scene.xml", "reference.npz", "profile.json", "input.npz")),
        ]:
            require(sha(f) == pins[str(f)], "parent hash drift")
            files.append(f)
        before = read(p / "profile.json")
        after = read(c / "profile.json")
        require(
            str(p) == r["tension_parent"]
            and all(
                v == after[k]
                for k, v in before.items()
                if k
                not in ("reference", "prediction", "planning_s", "hand_sha", "name", "ramp_ticks")
            )
            and all(sha(c / k) == sha(p / k) for k in ("scene.xml", "reference.npz"))
            and read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name]
            and audit["cases"][p.name] == read(p / "done.json"),
            "pair mismatch",
        )
        with np.load(p / "input.npz") as z:
            expected = commands(z["hands"], r)
            require(digest(expected) == r["hand_sha"] != before["hand_sha"], "hand schedule drift")
        if root == SURFACE:
            t = seed(r["source_key"])
            require(str(t) == before["surface_seed"], "template drift")
            template(t)
            for f in (
                t / "frames.npz",
                t / "replay.json",
                t.parent / "scene.xml",
                t.parent / "profile.json",
            ):
                require(sha(f) == pins[str(f)], "template file drift")
                files.append(f)
            files.append(p / "contact_fit.json")
        else:
            t = p / read(p / "done.json")["selected"]
            proof = read(t / "replay.json")
            require(
                proof["certified"] and proof["exact"] and proof["final_opposed"] == 50,
                "incomplete parent",
            )
            files.extend([t / "plan.json", t / "result.json", t / "replay.json"])
        files.extend([p / "done.json", p / "placement.json", p / "try00/result.json"])
    record["control"] = old["control"]
    record["metrics"] = old["metrics"]
    record["purpose"].update(
        baseline_paths=[str(root)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            f"Only the right hand gain after closure +16. Cubic transition over 30 ticks from .75 to {rows[0]['late_gain_pct'] / 100}, constant thereafter. Same reference, source, mode0, reset, earlier grasp, task and motion gates, placement projection and budget. Regenerate tokens from scratch, recompute G from current direct execution. Pair only identical offsets; report placement drift."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_tension.modify; inherited offline posture, no original latent, fixed generated tape for G."
    )

    if rows[0]["ramp_ticks"] != 12:
        record["purpose"]["planned_changes"] = [
            f"Only right-hand cubic duration changes from 12 to {rows[0]['ramp_ticks']} ticks. Same closure midpoint, endpoints and .75 gain. No late modification. Offline pose, reference for quality, mode0, all gates and G schedule unchanged. Regenerate tokens and G offsets from scratch. Report drift and compare only identical placements."
        ]
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "grail_tension.spread; no original tokens, same G projection."
        )
