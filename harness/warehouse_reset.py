"""Fixed generated command retries. Reproduce every direct hash before trying new resets."""

from pathlib import Path
import numpy as np
from warehouse import build as direct
from sonic_transfer.common import read, sha, require, ROOT

parent = ROOT / "experiments/2026-12/14/20261214_0232_humano_replay"


def previous(ep):
    return parent / "cases" / f"dojo_I04-{ep}"


def sites(ep):
    c = previous(ep)
    if ep == 2:
        center = np.array(read(c / "try10/plan.json")["offset"])
        prior = read(c / "try10/result.json")
        require(
            prior["quality"] and prior["warehouse"]["warnings"] == ["not_settled"], "near threshold"
        )
        offsets = [
            [i * 0.001, j * 0.001]
            for i, j in [
                (-2, 0),
                (-4, 0),
                (-6, 0),
                (-8, 0),
                (-10, 0),
                (-12, 0),
                (2, 0),
                (4, 0),
                (6, 0),
                (0, -1),
                (0, -2),
                (0, -3),
                (0, -4),
            ]
        ]
    else:
        require(ep == 0, "scope")
        prior = read(c / "try00/result.json")
        require(
            prior["warehouse"]["handle_peak_N"] > 100
            and prior["peak_impacts"]["external"]["pairs"][0][1] == "F07",
            "impact region",
        )
        # Delay approach to the handle and clear the right jamb at withdrawal.
        center = np.array([-0.035, -0.085])
        offsets = [
            [i * 0.01, j * 0.01]
            for i, j in [
                (0, 0),
                (0, 1),
                (0, -1),
                (-2, 0),
                (2, 0),
                (-2, 1),
                (-2, -1),
                (2, 1),
                (2, -1),
                (-4, 0),
                (0, -2),
                (0, 2),
                (-4, 1),
            ]
        ]
    return (center + np.array(offsets)).tolist()


def build(out, ep):
    r, q, b, h = direct(out, ep)
    r.update(
        factory_sites=sites(ep),
        prediction="Keep generated commands. Delay early lever contact for ep0. Resolve settling near the best clean crossing for ep2.",
    )
    return r, q, b, h


def verify(ep, a):
    orig = read(previous(ep) / "try00/result.json")
    for k in [
        "initial_sha",
        "motor_sha",
        "integration_sha",
        "steps",
        "trace_sha",
        "velocity_sha",
        "force_sha",
        "hand_sha",
        "token_sha",
        "metrics",
        "physical",
        "deformation",
        "flags",
    ]:
        require(a[k] == orig[k], "direct drift " + k)


def freeze(folder, record, files):
    prev = read(parent / "experiment.json")
    frozen = read(parent / "hashes.json")
    for k, v in read(parent / "contract.sha256").items():
        require(sha(parent / k) == v, "door contract")
    require(
        read(parent / "execution_audit.json")["passed"]
        and sha(parent / "physics.json") == frozen[str(parent / "physics.json")]
        and all(prev[k] == record[k] for k in ("budget", "control"))
        and prev["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and prev["runtime"]["model_hashes"] == record["runtime"]["model_hashes"],
        "matched conditions",
    )
    files.extend(
        parent / k
        for k in (
            "contract.sha256",
            "experiment.json",
            "physics.json",
            "execution_audit.json",
            "hashes.json",
        )
    )
    for r in record["cases"]:
        c = previous(r["episode"])
        new = folder / "cases" / r["name"]
        for k in ("scene.xml", "input.npz", "reference.npz", "profile.json"):
            require(sha(c / k) == frozen[str(c / k)], "prior input")
            files.append(c / k)
        files.extend(
            c / k
            for k in (
                "try00/result.json",
                "try10/result.json",
                "try10/plan.json",
                "placement.json",
                "done.json",
            )
        )
        require(
            not read(c / "done.json")["selected"]
            and r["factory_sites"] == sites(r["episode"])
            and all(sha(c / k) == sha(new / k) for k in ("scene.xml", "input.npz", "reference.npz"))
            and read(parent / "physics.json")[c.name] == read(folder / "physics.json")[new.name],
            "paired inputs",
        )
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only reset positions, exact lists in factory_sites. Require same direct integration, hand and token before XY retries. No per-case algorithm comparison. Record additional contact phase diagnostic for manual publication review."
        ],
    )
    record["pipeline"].update(
        planner_identity_and_prompt_hash="warehouse_reset.sites contact-guided calibration, no prompt",
        allowed_retry_changes=[
            "fixed generated latent and hands, shift initial robot XY per factory_sites"
        ],
    )
