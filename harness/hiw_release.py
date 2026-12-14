"""Shift only a verified left hand opening edge. Keep the source clock for evaluation."""

import numpy as np
from hiw_clearance import GAP, crouch, scheduled
from sonic_transfer.common import read, require, sha
from pathlib import Path

BASE = GAP.with_name("20261214_0638_humano_replay")
CASE = BASE / "cases/hiw_8-11-gap06-b22-g78"


def shift(h, release, delay):
    require(0 < delay <= 10 and h.shape[1] == 14, "opening delay")
    a = 65 + release - 14
    b = 65 + release + 12
    require(
        a > 0
        and b + delay < len(h)
        and np.all(h[a : a + 2, :7] == h[a, :7])
        and np.all(h[b - 2 : b + delay, :7] == 0),
        "release plateau",
    )
    y = h.copy()
    y[a : a + delay, :7] = h[a, :7]
    y[a + delay : b + delay, :7] = h[a:b, :7]
    return y


def build(out, delay):
    row, q, b, h = crouch(out, 22)
    row.update(
        release_delay=delay,
        command_release=65 + row["release"] + delay,
        prediction="Delay the single opening ramp to carry the bottle past the near side of the rim while the wrist advances. Same source-relative audit clock and late-contact veto.",
    )
    return row, q, b, shift(h, row["release"], delay)


def freeze(folder, record, files):
    for name, digest in read(BASE / "contract.sha256").items():
        require(sha(BASE / name) == digest, "release baseline")
    audit = read(BASE / "execution_audit.json")
    parent = read(BASE / "experiment.json")
    proof = CASE / "try01/result.json"
    old = read(proof)
    require(
        audit["passed"]
        and audit["cases"][CASE.name]["reason"] == "exhausted"
        and old["quality"]
        and old["above_bin"] > 0
        and not old["contained"],
        "miss",
    )
    files.extend(
        [proof]
        + [
            BASE / k
            for k in ("contract.sha256", "experiment.json", "hashes.json", "execution_audit.json")
        ]
    )
    hashes = read(BASE / "hashes.json")
    for f in [
        BASE / "physics.json",
        *(CASE / k for k in ("scene.xml", "reference.npz", "input.npz", "profile.json")),
        *(
            Path(__file__).parent / k
            for k in (
                "mobile.py",
                "hiw_clearance.py",
                "hiw_intake.py",
                "hiw_pitch.py",
                "gates.py",
                "dynamics.py",
                "tools/contact_quality.py",
                "tools/precision.py",
                "deposit.py",
                "openhlm_pad.py",
            )
        ),
    ]:
        require(sha(f) == hashes[str(f)], "drift " + str(f))
        files.append(f)
    record["control"]["stage_interfaces"][0]["stage"] = "ticks 0..269 incl offline wrist IK"
    record["control"]["stage_interfaces"].insert(1, parent["control"]["stage_interfaces"][1])
    require(
        record["control"] == parent["control"]
        and record["runtime"] == parent["runtime"]
        and all(
            record["physics"][k] == parent["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "control",
    )
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        spec = read(c / "profile.json")
        require(
            all(
                v == spec[k]
                for k, v in read(CASE / "profile.json").items()
                if k not in {"name", "hand_sha", "planning_s", "prediction"}
            )
            and spec["command_release"] == 65 + spec["release"] + spec["release_delay"]
            and all(sha(c / k) == sha(CASE / k) for k in ("scene.xml", "reference.npz"))
            and read(folder / "physics.json")[c.name] == read(BASE / "physics.json")[CASE.name],
            "pose and scene",
        )
        with np.load(CASE / "input.npz") as x, np.load(c / "input.npz") as y:
            require(
                all(np.array_equal(x[k], y[k]) for k in ("body", "initial"))
                and np.array_equal(y["hands"], shift(x["hands"], r["release"], r["release_delay"])),
                "hand adjustment",
            )
        record["budget"]["feedback_calls"] = (
            str(len(scheduled(r["mobile"], r["ticks"])))
            + " PLAN calls per complete direct run, none during G or independent replay"
        )
        require(record["budget"] == parent["budget"], "budget")
    for k in ("endpoint_error_definition", "arm_and_support", "phase_tracking"):
        record["metrics"][k] = parent["metrics"][k]
    record["pipeline"]["ordered_steps"][1] = parent["pipeline"]["ordered_steps"][1]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "hiw_release.shift, mobile.Mobile, runner.proposals"
    )
    record["control"]["stage_interfaces"][1]["upper_body_interface"] = (
        "Same 17 upper joints and velocities. Delay only the left Dex3 opening edge by release_delay ticks. Same source clock for all quality gates."
    )
    record["purpose"].update(
        baseline_paths=[str(CASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Left hand release timing only. Compare direct reset, then G on each fixed tape. All amplitudes, body references, initial state, source, geometry, V2 route, gates and clocks unchanged. No original latent. Proxy only."
        ],
    )
