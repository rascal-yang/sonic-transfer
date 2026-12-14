"""Retarget only the side rejected by verified per-hand fidelity on a certified H04 source."""

from pathlib import Path
import numpy as np
from sonic_transfer.common import ROOT, HAND, indices, read, sha, digest, require
from sonic_transfer.source import model
from tools.precision import aggregate, features, flags, LIMITS

PARENTS = {
    0: ("13/20261213_1958_humano_replay", "dojo_H04-0"),
    7: ("13/20261213_2017_humano_replay", "dojo_H04-7"),
    48: ("14/20261214_0016_humano_replay", "dojo_H04-48-h50"),
}


def metrics(m, ref, x):
    n = len(ref["pose"])
    v = aggregate(features(m, ref["pose"], ref["measured"], x[65 : 65 + n]))
    return dict(metrics=v, flags=flags(v))


def baseline(ep):
    batch, name = PARENTS[ep]
    c = ROOT / "experiments/2026-12" / batch / "cases" / name
    a = read(c.parents[1] / "execution_audit.json")
    require(a["passed"], "baseline audit")
    t = c / a["cases"][name]["selected"]
    proof = read(t / "replay.json")
    require(
        proof["certified"] and proof["exact"] and all(proof["matched"].values()),
        "source certificate",
    )
    with np.load(t / "frames.npz") as frames, np.load(c / "reference.npz") as ref:
        require(digest(frames["qpos"]) == proof["trace_sha"], "parent states")
        result = metrics(model(c), ref, frames["qpos"])
    require(result["flags"] in (["hand_rad.left.p95"], ["hand_rad.right.p95"]), "one hand only")
    return c, t, result


def blend(h, measured, side, limits, weight):
    require(
        len(h) == len(measured) + 100
        and h.shape[1:] == measured.shape[1:] == (14,)
        and side in (0, 1)
        and 0 < weight < 1
        and np.isfinite(measured).all()
        and limits.shape == (14, 2),
        "timing",
    )
    s = slice(7 * side, 7 * side + 7)
    t = np.clip(np.arange(len(h)) / 65, 0, 1)
    target = np.pad(np.clip(measured[:, s], *limits[s].T), ((65, 35), (0, 0)), mode="edge")
    out = h.copy()
    out[:, s] += weight * (t * t * (3 - 2 * t))[:, None] * (target - h[:, s])
    return out


def adjusted(m, h, measured, side, weight):
    limits = m.jnt_range[m.dof_jntid[indices(m, HAND) - 1]]
    return blend(h, measured, side, limits, weight)


def build(out, ep, pct):
    from adapters import dojobuild

    parent, trial, prior = baseline(ep)
    r, q, b, h = dojobuild(out, "H04", ep, ep == 48)
    side = int(prior["flags"] == ["hand_rad.right.p95"])
    with np.load(out / "reference.npz") as ref, np.load(parent / "input.npz") as old:
        require(
            all(np.array_equal(old[k], v) for k, v in (("initial", q), ("hands", h), ("body", b))),
            "parent reconstruction",
        )
        revised = adjusted(model(out), h, ref["measured"], side, pct / 100)
    r.update(
        washer_blend=pct / 100, refined_side=side, source_trial=str(trial), prior_fidelity=prior
    )
    r["reference"] += (
        " Adjust the failed side toward its measured angles, cubic warmup and endpoint hold. Body reference unchanged."
    )
    return r, q, b, revised


def freeze(folder, record, files):
    parents = []
    for row in record["cases"]:
        c, trial, prior = baseline(row["episode"])
        root = c.parents[1]
        parents.append(str(c))
        d = folder / "cases" / row["name"]
        for name, h in read(root / "contract.sha256").items():
            require(sha(root / name) == h, "baseline contract")
        files.extend(
            root / n
            for n in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
        )
        files.extend(trial / n for n in ("frames.npz", "replay.json", "plan.json"))
        hashes = read(root / "hashes.json")
        for f in [
            root / "physics.json",
            *(c / n for n in ("input.npz", "reference.npz", "profile.json", "scene.xml")),
        ]:
            require(sha(f) == hashes[str(f)], "parent drift " + str(f))
            files.append(f)
        old = read(root / "experiment.json")
        require(
            all(old[k] == record[k] for k in ("runtime", "control", "budget"))
            and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"]
            and all(
                v == record["physics"]["acceptance_thresholds"][k]
                for k, v in old["physics"]["acceptance_thresholds"].items()
            ),
            "parent controller",
        )
        require(
            read(root / "physics.json")[c.name] == read(folder / "physics.json")[d.name]
            and sha(c / "scene.xml") == sha(d / "scene.xml"),
            "washer scene",
        )
        with (
            np.load(c / "reference.npz") as ref,
            np.load(d / "reference.npz") as new,
            np.load(c / "input.npz") as orig,
            np.load(d / "input.npz") as inp,
        ):
            side = int(prior["flags"] == ["hand_rad.right.p95"])
            expected = adjusted(model(d), orig["hands"], ref["measured"], side, row["washer_blend"])
            require(
                row["refined_side"] == side
                and all(np.array_equal(ref[k], new[k]) for k in ("pose", "measured"))
                and all(np.array_equal(orig[k], inp[k]) for k in ("initial", "body"))
                and np.array_equal(expected, inp["hands"])
                and sha(row["raw"]) == read(c / "profile.json")["raw_sha"],
                "only declared hand",
            )
    files.extend(
        Path(__file__).with_name(k)
        for k in (
            "washer_refine.py",
            "precision.py",
            "training.py",
            "review_washer.py",
            "dataset.py",
        )
    )
    record["purpose"].update(
        baseline_paths=parents,
        hypothesis="Reduce one-sided finger error while retaining direct door contact, opening and stable hold.",
        planned_changes=[
            "Relative to each corresponding frozen certified trial, vary only the command on the failing hand. Interpolate toward clipped measured angles by washer_blend, cubic weight ramp ticks 0..65, hold final measured target for 35 ticks. Same reference, pose, physical gate, G, solver, budget and online mode0. Compare direct reset first. Additional publication veto on bilateral local fidelity may extend G. No source latent."
        ],
    )
    record["metrics"]["strict_washer"] = dict(
        limits=LIMITS,
        scope="Both hands, arms and pelvis-relative wrists on all source frames at 50 Hz",
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.washer_refine.build plus runner.proposals"
    )
