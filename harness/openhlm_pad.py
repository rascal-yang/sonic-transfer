"""One-factor pad approach paired to the independently replayed route115."""

from pathlib import Path
import numpy as np
from mobile import scheduled, targets
from openhlm_route import build as route
from openhlm_wrist import correction, old as registered
from sonic_transfer.common import ROOT, read, sha, require, digest
from sonic_transfer.source import model

BASE = ROOT / "experiments/2026-12/14/20261214_0305_humano_replay"
CASE = BASE / "cases/openhlm_redcan-32-route115"


def build(out, gain):
    row, q, b, h = route(out, 1.15, xy_gain=gain)
    row.update(
        pad_gain=gain,
        prediction="A smaller planar release offset may keep the can upright inside the pad with lower wrist deviation. Fixed vertical and tilt correction, same feedback return.",
        reference=row["reference"]
        + " Scale only planar translation toward the pad by "
        + str(gain)
        + ".",
    )
    return row, q, b, h


def fidelity(m, ref, x):
    from tools.precision import features, aggregate, flags

    p = ref["pose"]
    scores = aggregate(features(m, p, ref["measured"], x[65 : 65 + len(p)]))
    issues = flags(scores, proxy=True)
    require("hand_rad.unavailable" in issues, "unexpected finger reference")
    return dict(
        metrics=scores,
        flags=issues,
        violations=[f for f in issues if f not in ("review_only", "hand_rad.unavailable")],
        training_allowed=False,
    )


def freeze(folder, record, files):
    from tools.precision import LIMITS

    for key, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / key) == h, "route115 contract drift")
    hashes = read(BASE / "hashes.json")
    from openhlm_turn import base as wrist_base

    wrist_hash = wrist_base / "hashes.json"
    raw_hash = registered.parents[1] / "hashes.json"
    for evidence, source in [
        (wrist_hash, hashes),
        (raw_hash, read(wrist_hash)),
        (registered / "try00/result.json", read(wrist_hash)),
        (registered / "input.npz", read(raw_hash)),
    ]:
        require(sha(evidence) == source[str(evidence)], f"registration chain {evidence}")
        files.append(evidence)
    for path in [
        BASE / "physics.json",
        *(CASE / k for k in ("scene.xml", "profile.json", "input.npz", "reference.npz")),
    ]:
        require(sha(path) == hashes[str(path)], f"route115 input drift {path}")
        files.append(path)
    files.extend(
        BASE / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "runtime.json",
        )
    )
    files.extend(CASE / "try00" / k for k in ("result.json", "replay.json"))
    files.extend(
        Path(__file__).resolve().parent / "tools" / (k + ".py")
        for k in ("precision", "dataset", "training")
    )
    audit = read(BASE / "execution_audit.json")
    replay = read(CASE / "try00/replay.json")
    require(
        audit["passed"]
        and audit["cases"][CASE.name]["selected"] == "try00"
        and replay["certified"]
        and replay["exact"]
        and all(replay["matched"].values()),
        "missing baseline",
    )
    parent = read(BASE / "experiment.json")
    prior = read(CASE / "profile.json")
    control = record["control"]
    stage = control["stage_interfaces"][0]
    expected = parent["control"]["stage_interfaces"][0]
    stage.update({k: expected[k] for k in ("ik_used", "target_source", "lower_body_interface")})
    require(
        control == parent["control"]
        and record["runtime"] == parent["runtime"]
        and all(
            record["physics"][k] == parent["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "route115 conditions",
    )
    with np.load(CASE / "input.npz") as source:
        for r in record["cases"]:
            c = folder / "cases" / r["name"]
            require(
                all(sha(c / k) == sha(CASE / k) for k in ("scene.xml", "reference.npz"))
                and read(folder / "physics.json")[r["name"]]
                == read(BASE / "physics.json")[CASE.name],
                "scene mismatch",
            )
            require(
                all(
                    np.array_equal(r[k], prior[k])
                    for k in (
                        "mobile",
                        "pad_xy",
                        "object_start",
                        "closure",
                        "release",
                        "ticks",
                        "hand_sha",
                        "initial_sha",
                        "source_key",
                        "raw_sha",
                        "prefix",
                        "tail",
                        "source_token_copy",
                        "source_token_mix",
                        "proxy",
                    )
                )
                and r["proxy"]
                and 0 < r["pad_gain"] < 1,
                "route115 pairing",
            )
            m = model(c)
            with np.load(c / "input.npz") as z, np.load(registered / "input.npz") as orig:
                b, h = orig["body"], orig["hands"]
                full, _ = correction(m, b, h, r, 1.0)
                planned, _ = correction(m, b, h, r, 1.0, xy_gain=r["pad_gain"])
                require(
                    np.array_equal(full, source["body"])
                    and np.array_equal(planned, z["body"])
                    and np.array_equal(full[:, :-7], planned[:, :-7])
                    and all(np.array_equal(source[k], z[k]) for k in ("initial", "hands"))
                    and digest(targets(m, planned)) == r["local_sha"],
                    "right arm planar IK only",
                )
            record["budget"]["feedback_calls"] = (
                str(len(scheduled(r["mobile"], r["ticks"])))
                + " PLAN calls per complete direct episode, none in XY placement or certification."
            )
            require(record["budget"] == parent["budget"], "route115 budget")
    record["purpose"].update(
        baseline_paths=[str(CASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only planar release translation gain in right arm IK. Fixed measured trajectory, timing, tilt, vertical, hands, planner and reset. Same physical gates and G retries. Additional review screen on both arms and wrists for publication, report physical outcome separately. No source tokens."
        ],
    )
    record["metrics"]["pad_review"] = dict(
        limits=LIMITS,
        span="Measured source span after 65 ticks, both sides pelvis frame. Missing gripper data precludes training. Review only.",
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "openhlm_pad.build, openhlm_wrist.correction, mobile.Mobile, runner.proposals"
    )
