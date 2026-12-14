"""Initialize Dojo hand tracking from measured opening state. No copied source body action."""

from pathlib import Path
import numpy as np
from retail import ANCHOR, ranked
from sonic_transfer.common import read, require, sha, digest, HAND, indices
from sonic_transfer.source import model

BASE = ANCHOR.with_name("20261214_0549_humano_replay")


def opening(h, measured, limits):
    require(
        h.shape == (len(measured) + 100, 14)
        and len(measured) > 100
        and limits.shape == (14, 2)
        and np.isfinite(measured).all(),
        "opening timeline",
    )
    # Make the true reset command continuous, reach measured frame 0 before the source starts.
    y = h.copy()
    start = np.clip(measured[0], *limits.T)
    t = np.clip(np.arange(65) / 55.0, 0, 1)
    y[:65] = t[:, None] ** 2 * (3 - 2 * t[:, None]) * start
    w = np.clip((np.arange(50) - 42) / 8.0, 0, 1)
    w = w * w * (3 - 2 * w)
    y[65:115] = np.clip((1 - w[:, None]) * measured[:50] + w[:, None] * h[65:115], *limits.T)
    return y


def build(out, ep):
    r, q, b, h = ranked(out, ep)
    m = model(out)
    lim = m.jnt_range[m.dof_jntid[indices(m, HAND) - 1]]
    require(r["closure"] > 100 and np.allclose(q[indices(m, HAND)], 0), "opening scope")
    with np.load(out / "reference.npz") as z:
        corrected = opening(h, z["measured"], lim)
    r.update(opening_ticks=50, previous_hand_sha=digest(h))
    r["reference"] += (
        " Both hands ramp from zero to first measured angles over 55 preparation ticks. Same-frame measured fingers on source ticks 0-49 with cubic return to raw targets over ticks 42-50. From tick 50 on use unchanged baseline fingers."
    )
    return r, q, b, corrected


def check(folder, record, files):
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "opening baseline contract")
    old = read(BASE / "experiment.json")
    audit = read(BASE / "execution_audit.json")
    hashes = read(BASE / "hashes.json")
    require(
        audit["passed"]
        and all(record[k] == old[k] for k in ("runtime", "control", "metrics", "budget"))
        and record["physics"]["acceptance_thresholds"] == old["physics"]["acceptance_thresholds"]
        and record["pipeline"]["basket_publication"] == old["pipeline"]["basket_publication"],
        "opening baseline settings",
    )
    files.extend(
        BASE / k
        for k in (
            "experiment.json",
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
            "physics.json",
        )
    )
    require(sha(BASE / "physics.json") == hashes[str(BASE / "physics.json")], "parent dynamics")
    for r in record["cases"]:
        p = BASE / "cases" / f"dojo_R02-{r['episode']}-bar"
        c = folder / "cases" / r["name"]
        require(
            audit["cases"][p.name]["reason"] == "exhausted" and r["opening_ticks"] == 50,
            "parent eligible",
        )
        for f in [p / k for k in ("profile.json", "reference.npz", "scene.xml", "input.npz")] + [
            Path(r["raw"])
        ]:
            require(sha(f) == hashes[str(f)], "parent freeze")
            files.append(f)
        files.extend(p.glob("try*/result.json"))
        prior = read(p / "profile.json")
        spec = read(c / "profile.json")
        require(
            prior["hand_sha"] == r["previous_hand_sha"]
            and all(
                prior[k] == spec[k]
                for k in prior
                if k not in ("name", "hand_sha", "reference", "planning_s")
            )
            and sha(c / "scene.xml") == sha(p / "scene.xml")
            and read(BASE / "physics.json")[p.name] == read(folder / "physics.json")[c.name],
            "paired commands and scene",
        )
        m = model(c)
        with (
            np.load(c / "reference.npz") as ref,
            np.load(p / "reference.npz") as prev,
            np.load(p / "input.npz") as a,
            np.load(c / "input.npz") as z,
        ):
            lim = m.jnt_range[m.dof_jntid[indices(m, HAND) - 1]]
            require(
                all(np.array_equal(ref[k], prev[k]) for k in ("pose", "measured"))
                and np.array_equal(z["hands"][115:], a["hands"][115:])
                and np.array_equal(z["hands"], opening(a["hands"], ref["measured"], lim))
                and not np.array_equal(z["hands"], a["hands"]),
                "opening audit",
            )
    files.append(Path(__file__))
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Can matching initial finger opening remove excess hand deviation without changing task handling?",
        planned_changes=[
            "Only hand commands in preparation and first 50 source frames. No change in later fingers, phase, body references, metrics, tilt veto, runtime or budget. Re-encode measured pose online and reproject measured G sites on this complete action."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] += (
        " tools.retail_start.opening, no prompt or source tokens."
    )
