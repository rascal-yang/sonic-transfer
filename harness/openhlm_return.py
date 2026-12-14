"""Vary only the approach distance of the return planner after the can has been put down."""

import numpy as np
from pathlib import Path
from openhlm_retreat import build as withdraw, BASE
from sonic_transfer.source import model
from sonic_transfer.common import sha, read, require
from mobile import scheduled

ROOT = BASE.parent / "20261214_0606_humano_replay"
PARENT = ROOT / "cases/openhlm_redcan-32-out32"


def limit(m, cm):
    return float(m.body("black_table").pos[1] - m.geom("black_table").size[1] - cm / 100)


def build(out, cm):
    row, q, b, h = withdraw(out, 32, "out")
    row["mobile"]["table_y_limit"] = limit(model(out), cm)
    row.update(
        edge_cm=cm,
        prediction="A wider table clearance target after tick 1270 may prevent the hip impact during return without changing the grasp, release or wrist motion.",
    )
    return row, q, b, h


def freeze(folder, record, files):
    from tools.precision import LIMITS

    for k, h in read(ROOT / "contract.sha256").items():
        require(sha(ROOT / k) == h, "out32 contract")
    parent = read(ROOT / "experiment.json")
    prior = read(PARENT / "profile.json")
    control = read(PARENT / "try00/result.json")
    require(
        read(ROOT / "execution_audit.json")["passed"]
        and control["physical"]
        and "external_peak" in control["flags"]
        and not control["pad_fidelity"]["violations"],
        "out32 physical control",
    )
    files.extend(
        ROOT / k
        for k in (
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
            "runtime.json",
            "experiment.json",
        )
    )
    files.append(PARENT / "try00/result.json")
    frozen = read(ROOT / "hashes.json")
    for p in [
        ROOT / "physics.json",
        *(PARENT / k for k in ("scene.xml", "reference.npz", "input.npz", "profile.json")),
        *(
            Path(__file__).parent / "tools" / (k + ".py")
            for k in ("precision", "dataset", "training")
        ),
        *(Path(p) for p in frozen if "0259_humano_replay/cases/openhlm_redcan-32-register" in p),
    ]:
        require(sha(p) == frozen[str(p)], "out32 frozen input " + str(p))
        files.append(p)
    stage = record["control"]["stage_interfaces"][0]
    stage.update(
        {
            k: parent["control"]["stage_interfaces"][0][k]
            for k in ("ik_used", "target_source", "lower_body_interface")
        }
    )
    require(
        parent["control"] == record["control"]
        and parent["runtime"] == record["runtime"]
        and all(
            record["physics"][k] == parent["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "out32 conditions",
    )
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        require(
            all(sha(c / k) == sha(PARENT / k) for k in ("scene.xml", "reference.npz", "input.npz"))
            and read(folder / "physics.json")[c.name] == read(ROOT / "physics.json")[PARENT.name],
            "out32 fixed reference and reset",
        )
        require(
            all(
                np.array_equal(r[k], prior[k])
                for k in (
                    "closure",
                    "release",
                    "withdraw_mm",
                    "withdraw_axis",
                    "local_sha",
                    "ticks",
                    "pad_gain",
                    "source_key",
                    "raw_sha",
                    "pad_xy",
                    "object_start",
                    "hand_sha",
                    "initial_sha",
                    "source_token_copy",
                    "source_token_mix",
                    "proxy",
                )
            )
            and r["proxy"],
            "out32 profile",
        )
        m = model(c)
        require(
            prior["mobile"]["table_y_limit"] == limit(m, 26)
            and r["mobile"] == dict(prior["mobile"], table_y_limit=limit(m, r["edge_cm"]))
            and r["mobile"]["start"] == 1270,
            "only planner clearance",
        )
        record["budget"]["feedback_calls"] = (
            str(len(scheduled(r["mobile"], r["ticks"])))
            + " PLAN calls per complete direct episode, none in XY placement or certification."
        )
        require(record["budget"] == parent["budget"], "budget")
    stage["lower_body_interface"] = stage["lower_body_interface"].replace(
        "minus 26 cm", "minus edge_cm per case"
    )
    record["metrics"]["pad_review"] = parent["metrics"]["pad_review"]
    require(record["metrics"]["pad_review"]["limits"] == LIMITS, "screen drift")
    record["purpose"].update(
        baseline_paths=[str(PARENT)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "Only vary table-edge clearance in the post-release V2 return leg planner. Compare direct episodes. G retries per generated tape, no source latent. Same wrist withdrawal, reset, finger commands, timing, quality and task acceptance. Review only."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "openhlm_return.build, mobile.Mobile, runner.proposals"
    )
