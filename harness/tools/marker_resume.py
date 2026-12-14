"""Continue only the untested suffix of a verified G list after a terminal contact rejection."""

from pathlib import Path
import numpy as np
import shutil
from marker_contact import DAY, SEEDS, template, fit, sites
from sonic_transfer.common import read, require, sha, digest, save
from sonic_transfer.source import model
from tools.review_marker import review


def anchor(ep):
    paths = sorted(DAY.glob(f"*_humano_replay*/cases/dojo_O03-{ep}-*-surface-late*"))
    matched = [
        p
        for p in paths
        if p.name.split("-")[-1].startswith("late")
        and (p.parents[1] / "execution_audit.json").exists()
        and read(p / "done.json")["selected"]
    ]
    require(len(matched) == 1, "one certified late parent")
    return matched[0]


def rejected(c):
    p = c / read(c / "done.json")["selected"]
    proof = read(p / "replay.json")
    with np.load(p / "frames.npz") as z:
        q = review(model(c), z["qpos"], proof)
    require(
        proof["certified"]
        and proof["exact"]
        and all(proof["matched"].values())
        and q["warnings"] == ["terminal_marker_contact_review"]
        and not q["final_opposition"],
        "only final geometry rejects",
    )
    return p, q


def build(out, ep):
    c = anchor(ep)
    p, quality = rejected(c)
    r = read(c / "profile.json")
    k = int(p.name[3:])
    require(0 < k < 13, "no untested suffix")
    r.update(
        resume_marker=str(c),
        skip_sites=k,
        prior_geometry=quality,
        prediction="Continue the unchanged G list after an exported trial failed terminal opposition. Require geometry before certifying.",
    )
    r["reference"] += (
        " Reconstruct and check all direct tape hashes, keep body and hand commands unchanged. No source latent."
    )
    for f in ["scene.xml", "reference.npz"]:
        shutil.copyfile(c / f, out / f)
    with np.load(c / "input.npz") as z:
        return r, z["initial"], z["body"], z["hands"]


def thumb(h, amount):
    from sonic_transfer.common import HAND

    require(amount in (2, 4, 6, 8) and HAND[8] == "right_hand_thumb_1_joint", "thumb channel")
    v = h.copy()
    u = np.clip((np.arange(len(v)) - (len(v) - 26)) / 15, 0, 1)
    v[:, 8] -= (amount * 0.01) * u**2 * (3 - 2 * u)
    return v


def grip(out, ep, amount):
    r, q, b, h = build(out, ep)
    v = thumb(h, amount)
    r.update(
        thumb_amount=amount,
        skip_sites=0,
        prediction="Maintain opposing thumb contact at the final frame with a small thumb flexion ramp after lifting.",
    )
    r["reference"] = (
        read(anchor(ep) / "profile.json")["reference"]
        + f" Change right thumb joint 1 only by {-amount * 0.01} rad smoothly in final 25 commands. Repeat G from newly measured hands, no latent reuse."
    )
    return r, q, b, v


def project(case, m, r, x, a):
    c = Path(r["resume_marker"])
    prev = read(c / "try00/result.json")
    require(
        "thumb_amount" in r
        or (
            not a["accepted"]
            and all(
                a[k] == prev[k]
                for k in (
                    "token_sha",
                    "hand_sha",
                    "initial_sha",
                    "force_sha",
                    "trace_sha",
                    "integration_sha",
                    "motor_sha",
                    "steps",
                )
            )
        ),
        "reconstructed tape mismatch",
    )
    fits = [fit(m, x, 65 + r["closure"], template(path)) for path in SEEDS]
    choices = sites(fits, np.array(r["object_start"][:2]))
    require(
        choices
        == read(c / "contact_fit.json")["offsets"]
        == read(c / "placement.json")["offsets"][1:],
        "changed G proposals",
    )
    save(
        case / "contact_fit.json",
        dict(fits=fits, offsets=choices, skip_sites=r["skip_sites"], trace=a["trace_sha"]),
    )
    return choices[r["skip_sites"] :]


def check(folder, record, files):
    import json

    rows = record["cases"]
    require(len(rows) == 1, "one continuation")
    r = rows[0]
    p = anchor(r["episode"])
    root = p.parents[1]
    t, q = rejected(p)
    require(
        str(p) == r["resume_marker"]
        and (r["skip_sites"] == 0 if "thumb_amount" in r else t.name == f"try{r['skip_sites']:02d}")
        and q == r["prior_geometry"],
        "rejection drift",
    )
    files.extend([Path(__file__), Path(__file__).with_name("review_marker.py")])
    for f in (
        "contract.sha256",
        "execution_audit.json",
        "hashes.json",
        "experiment.json",
        "physics.json",
    ):
        files.append(root / f)
    require(
        all(sha(root / k) == h for k, h in read(root / "contract.sha256").items())
        and read(root / "execution_audit.json")["cases"][p.name] == read(p / "done.json"),
        "baseline proof",
    )
    pins = read(root / "hashes.json")
    for f in [
        root / "physics.json",
        *(p / k for k in ("input.npz", "reference.npz", "profile.json", "scene.xml")),
        *(t / k for t in SEEDS for k in ("frames.npz", "replay.json")),
        Path(__file__).parents[1] / "marker_contact.py",
    ]:
        require(sha(f) == pins[str(f)], "input drift " + str(f))
        files.append(f)
    files.extend(
        [
            p / "done.json",
            p / "try00/result.json",
            p / "contact_fit.json",
            p / "placement.json",
            t / "replay.json",
            t / "frames.npz",
        ]
    )
    old = read(root / "experiment.json")
    new = folder / "cases" / r["name"]
    profile = read(new / "profile.json")
    require(
        all(
            v == profile[k]
            for k, v in read(p / "profile.json").items()
            if k not in ("name", "planning_s", "reference", "prediction")
            and not (k == "hand_sha" and "thumb_amount" in r)
        )
        and all(sha(new / f) == sha(p / f) for f in ("scene.xml", "reference.npz"))
        and old["budget"] == record["budget"]
        and old["runtime"] == record["runtime"]
        and old["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and old["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda v: v.tolist()))
        and read(root / "physics.json")[p.name] == read(folder / "physics.json")[new.name],
        "baseline mismatch",
    )
    record["metrics"] = old["metrics"]
    record["metrics"]["terminal_geometry"] = (
        "Keep the training marker review during search, replay and export. No support, final opposition, last 25 minimum clearance 3 cm."
    )
    record["control"] = old["control"]
    record["purpose"].update(
        baseline_paths=[str(root)],
        hypothesis=r["prediction"],
        planned_changes=[
            "No change in action, initial state, original task, support, placement or motion thresholds. Only apply existing terminal marker training veto before stopping the search. Reconstruct direct full mode0 tape by exact hashes then continue untried XY suffix after skip_sites. Extra run budget, no rate comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.marker_resume, marker_contact, tools.review_marker. No source token. Existing pose and hand reference."
    )

    if "thumb_amount" in r:
        from sonic_transfer.common import HAND

        with np.load(p / "input.npz") as z:
            v = thumb(z["hands"], r["thumb_amount"])
            low, high = model(new).joint(HAND[8]).range
            require(
                digest(v) == r["hand_sha"]
                and low <= min(v[:, 8])
                and max(v[:, 8]) <= high
                and r["ticks"] - 26 > r["closure"] + 65 + 55,
                "hand command drift",
            )
        record["purpose"]["planned_changes"] = [
            f"Only right thumb_1 command changes. Ramp from zero at N-26 to {-r['thumb_amount'] * 0.01} rad additional flexion by N-11 and maintain through the terminal tick. Original scene, body, initial pose, other fingers, source fidelity, timing and task thresholds retained. Run full new mode0 action and recompute G from measured finger contact templates, verify same XY list (contacts predate correction). Same terminal training veto applied before candidate selection, so compare corresponding positions. No extra source tokens."
        ]
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "tools.marker_resume.grip, marker_contact and tools.review_marker. Offline reference, terminal thumb adjustment, no latent inheritance."
        )
