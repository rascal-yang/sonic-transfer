"""Matched right-hand correction for certified SIMPLE sweeps outside the precision set."""

from pathlib import Path
import shutil
import numpy as np
from sonic_transfer.common import ROOT, HAND, indices, read, sha, digest, require
from sonic_transfer.source import model

BASE = ROOT / "experiments/2026-12/14/20261214_0520_humano_replay"
PARENTS = (BASE, BASE.with_name("20261214_0524_humano_replay"))
ASSETS = ("reference.npz", "scene.xml", "ik.json")


def parent(ep, run=None):
    if run is not None:
        from datetime import datetime

        require(datetime.strptime(run, "%Y%m%d_%H%M").strftime("%Y%m%d_%H%M") == run, "run id")
        path = (
            ROOT
            / "experiments"
            / (run[:4] + "-" + run[4:6])
            / run[6:8]
            / (run + "_humano_replay")
            / "cases"
            / f"simple_faucet-{ep}-approach"
        )
        require(read(path / "profile.json").get("approach_transfer") is True, "approach parent")
        return path
    hits = [c for p in PARENTS for c in p.glob(f"cases/simple_faucet-{ep}-*")]
    require(len(hits) == 1, "missing or ambiguous paired source")
    return hits[0]


def blend(h, measured, limits, weight=0.5):
    require(weight in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50), "hand mix")
    require(
        h.shape == (len(measured) + 100, 14)
        and measured.shape[1:] == (14,)
        and len(measured) > 0
        and np.isfinite(measured).all()
        and np.all(h[-36:] == h[-1]),
        "right hand timeline",
    )
    corrected = h.copy()
    corrected[65:-35, 7:] = np.clip(
        (1 - weight) * h[65:-35, 7:] + weight * measured[:, 7:], *limits.T
    )
    corrected[-35:, 7:] = corrected[-36, 7:]
    return corrected


def commands(p, weight=0.5):
    m = model(p)
    with np.load(p / "input.npz") as z, np.load(p / "reference.npz") as ref:
        limits = m.jnt_range[m.dof_jntid[indices(m, HAND)[7:] - 1]]
        return z["initial"], z["body"], blend(z["hands"], ref["measured"], limits, weight)


def build(out, ep, run=None, weight=0.5):
    p = parent(ep, run)
    r = read(p / "profile.json")
    for k in ASSETS:
        shutil.copyfile(p / k, out / k)
    if run is not None:
        r["paired_approach_run"] = run
    r.update(hand_parent=str(p), right_hand_mix=weight, original_hand_sha=r["hand_sha"])
    r["reference"] += (
        f" Right fingers only, mix the .62-scaled command toward same-frame source measured angles by {weight:.2f}, clip to joint range, hold last for 35 ticks. No change in preparation."
    )
    return r, *commands(p, weight)


def match(folder, record, files):
    roots = set()
    run = record["cases"][0].get("paired_approach_run")
    weight = record["cases"][0]["right_hand_mix"]
    require(
        all(
            r.get("paired_approach_run") == run and r["right_hand_mix"] == weight
            for r in record["cases"]
        ),
        "matched parent and mix",
    )
    if run is not None:
        record["metrics"]["approach"] = read(
            parent(record["cases"][0]["episode"], run).parents[1] / "experiment.json"
        )["metrics"]["approach"]
    for r in record["cases"]:
        p = parent(r["episode"], run)
        root = p.parents[1]
        roots.add(str(root))
        c = folder / "cases" / r["name"]
        for k, h in read(root / "contract.sha256").items():
            require(sha(root / k) == h, "parent contract")
        old = read(root / "experiment.json")
        require(
            all(old[k] == record[k] for k in ("metrics", "budget", "runtime"))
            and old["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
            and all(
                old["physics"][k] == record["physics"][k]
                for k in ("pd_parameters", "acceptance_thresholds")
            ),
            "parent setup",
        )
        frozen = read(root / "hashes.json")
        for f in [
            root / "physics.json",
            p / "profile.json",
            p / "input.npz",
            Path(r["raw"]),
            *[p / k for k in ASSETS],
        ]:
            require(frozen[str(f)] == sha(f), "parent drift " + str(f))
            files.append(f)
        audit = read(root / "execution_audit.json")
        done = audit["cases"][p.name]
        require(done["selected"] and done == read(p / "done.json"), "no certified parent")
        files.append(p / "done.json")
        if run is not None:
            for name in (
                "clearance.py",
                "gates.py",
                "dynamics.py",
                "simple_turn.py",
                "tools/precision.py",
                "tools/faucet_approach.py",
                "tools/faucet_transfer.py",
            ):
                f = Path(__file__).parents[1] / name
                require(sha(f) == frozen[str(f)], "implementation drift " + name)
                files.append(f)
        trial = p / done["selected"]
        proof = read(trial / "replay.json")
        result = read(trial / "result.json")
        require(
            audit["passed"]
            and result["accepted"]
            and proof["certified"]
            and proof["exact"]
            and all(proof["matched"].values())
            and result["integration_sha"] == proof["integration_sha"]
            and "hand_rad.right.p95" in result["faucet_fidelity"]["flags"],
            "parent selection",
        )
        files.extend(
            root / k
            for k in ("experiment.json", "contract.sha256", "hashes.json", "execution_audit.json")
        )
        files.extend([trial / "result.json", trial / "replay.json"])
        prior = read(p / "profile.json")
        require(
            read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name],
            "physics mismatch",
        )
        require(
            r["right_hand_mix"] == weight
            and r["hand_parent"] == str(p)
            and r["original_hand_sha"] == prior["hand_sha"]
            and all(
                prior[k] == read(c / "profile.json")[k]
                for k in prior
                if k not in ("name", "planning_s", "reference", "hand_sha")
            )
            and all(sha(p / k) == sha(c / k) for k in ASSETS),
            "unmatched reference",
        )
        require(
            [digest(a) for a in commands(p, weight)]
            == [r[k + "_sha"] for k in ("initial", "body", "hand")],
            "paired commands",
        )
    require(
        len(
            {
                read(Path(x) / "experiment.json")["control"]["stage_interfaces"][0]["target_source"]
                for x in roots
            }
        )
        == 1,
        "parent control",
    )
    record["control"] = old["control"]
    record["control"]["stage_interfaces"][0]["target_source"] += (
        f" Right hand only, {weight:.0%} measured joint weight in mix of scaled targets and measured source joint angles, clipped to joint limits. Hold corrected terminal target."
    )
    record["purpose"].update(
        baseline_paths=sorted(roots),
        hypothesis="Reduce measured right finger deviation on certified centered faucet transfers without losing stable rotation.",
        planned_changes=[
            "Only right finger command in the source window and terminal hold. Retain initial state, scene, body reference, timing, left hand, SONIC, G projection rule, physics and all gates. New online encoding and placement projection for changed commands. Selected on prior finger error."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.faucet_hand.build on matched centered inputs. No token access or prompts. Original G placement on new measured motion."
    )
    files.extend(
        Path(__file__).with_name(n)
        for n in ("precision.py", "training.py", "dataset.py", "review_washer.py")
    )
