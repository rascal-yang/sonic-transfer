"""Validate phase-ranked faucet inputs against the single certified 0404 sweep16 implementation."""

import tempfile
from pathlib import Path
import numpy as np
from simple_screen import CODE, PARENT, SEED, transfer, remaining, fingerprints
from simple_inputs import PINS, resolve, check as verify_input
from simple_turn import TASK, XML
from sonic_transfer.common import read, require, sha, digest
from sonic_transfer.source import model


def validate_manifest(data):
    require(fingerprints() == data["fingerprints"], "screen changed")
    c = data["cohorts"][CODE]
    require(
        c["seed"] == str(SEED) and read(SEED / "profile.json")["raw_sha"] == c["seed_sha"],
        "seed drift",
    )
    rows = c["rows"]
    require(
        [v["episode"] for v in rows] == remaining()
        and len({r["raw_sha"] for r in rows}) == len(rows),
        "SIMPLE universe",
    )
    for v in rows:
        ep = v["episode"]
        require(
            v["selector"] == f"simple:faucet-{ep}-transfer" and v["raw_sha"] == resolve(ep)[3],
            "wrong selector or SHA",
        )
        require(v["status"] in ("eligible", "excluded", "technical"), "unknown status")
        if v["status"] == "eligible":
            require(np.isfinite(v["distance"]) and v["distance"] >= 0, "rank")
    return c


def require_seed(files):
    for name, h in read(PARENT / "contract.sha256").items():
        require(sha(PARENT / name) == h, "seed contract")
    frozen = read(PARENT / "hashes.json")
    files.extend(
        PARENT / k
        for k in [
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "runtime.json",
        ]
    )
    for f in [
        PARENT / "physics.json",
        TASK,
        XML,
        *[SEED / k for k in ("input.npz", "reference.npz", "scene.xml", "profile.json", "ik.json")],
    ]:
        require(sha(f) == frozen[str(f)], "seed input " + str(f))
        files.append(f)
    audit = read(PARENT / "execution_audit.json")
    cert = read(SEED / "try02/replay.json")
    files.extend([SEED / "try02/replay.json", SEED / "try02/result.json"])
    require(
        audit["passed"]
        and audit["cases"][SEED.name]["selected"] == "try02"
        and cert["certified"]
        and all(cert["matched"].values())
        and cert["integration_sha"] == read(SEED / "try02/result.json")["integration_sha"],
        "seed proof",
    )
    with tempfile.TemporaryDirectory() as td, np.load(SEED / "input.npz") as z:
        path = Path(td)
        _, q, b, h = transfer(path, 539)
        require(
            sha(path / "scene.xml") == sha(SEED / "scene.xml")
            and all(
                np.array_equal(v, z[k]) for k, v in [("initial", q), ("body", b), ("hands", h)]
            ),
            "seed reproduction",
        )
        with np.load(path / "reference.npz") as ref, np.load(SEED / "reference.npz") as expected:
            require(
                all(np.array_equal(ref[k], expected[k]) for k in expected.files), "reference drift"
            )
    return read(PARENT / "experiment.json")


def freeze(folder, record, files):
    old = require_seed(files)
    prior = read(SEED / "profile.json")
    require(
        all(old[k] == record[k] for k in ("runtime", "control", "budget"))
        and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"],
        "interface drift",
    )
    thresholds = old["physics"]["acceptance_thresholds"].copy()
    thresholds.pop("faucet")
    require(thresholds == record["physics"]["acceptance_thresholds"], "gate drift")
    record["physics"]["acceptance_thresholds"]["faucet"] = old["physics"]["acceptance_thresholds"][
        "faucet"
    ].replace("2+ hand force", "2+ finger force")
    record["physics"]["acceptance_source_and_hash"].update(
        {str(f): sha(f) for f in [TASK, Path(__file__).with_name("simple_turn.py")]}
    )
    files.extend(PINS)
    rows = record["cases"]
    require(len(set(r["raw_sha"] for r in rows)) == len(rows), "duplicate source")
    for r in rows:
        c = folder / "cases" / r["name"]
        require(
            r["episode"] in remaining()
            and verify_input(r["episode"])["length"] + 100 == r["ticks"]
            and r["raw_sha"] == resolve(r["episode"])[3],
            "held-out input",
        )
        require(
            r["simple_transfer"]
            and all(
                prior[k] == r[k]
                for k in (
                    "revision",
                    "lane",
                    "asset",
                    "instruction",
                    "source",
                    "task",
                    "contact_bias",
                    "right_finger_gain",
                    "sweep_cm",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                )
            ),
            "recipe drift",
        )
        m = model(c)
        require(m.opt.timestep == 0.005 and m.nu == 43, "physics")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            if "balance_mode" in r:
                from tools.faucet_center import prepared

                if "paired_approach_run" in r:
                    from tools.faucet_hand import build

                    row, q, b, h = build(
                        path, r["episode"], r["paired_approach_run"], r["right_hand_mix"]
                    )
                elif r.get("approach_transfer"):
                    from tools.faucet_transfer import build

                    row, q, b, h = build(path, r["episode"])
                    require(row["approach_dls"] == r["approach_dls"], "approach diagnostics")
                elif "outward_rad" in r:
                    from tools.faucet_approach import outward

                    row, q, b, h = outward(path, r["episode"], round(100 * r["outward_rad"]))
                elif "tuck_rad" in r:
                    from tools.faucet_approach import tuck

                    row, q, b, h = tuck(path, r["episode"], round(100 * r["tuck_rad"]))
                elif "approach_cm" in r:
                    from tools.faucet_approach import build

                    row, q, b, h = build(path, r["episode"], r["approach_cm"])
                elif "right_hand_mix" in r:
                    from tools.faucet_hand import build

                    row, q, b, h = build(path, r["episode"])
                elif r.get("faucet_holdout"):
                    from tools.faucet_holdout import build

                    row, q, b, h = build(path, r["episode"])
                else:
                    row, q, b, h = prepared(path, r["episode"], r["balance_mode"])
                require(
                    all(
                        row[k] == r[k]
                        for k in (
                            "balance_cm",
                            "balance_mode",
                            "nominal_wrist_p95_m",
                            "sweep_parent",
                        )
                    ),
                    "center reconstruction",
                )
            else:
                row, q, b, h = transfer(path, r["episode"])
            require(
                [digest(v) for v in (q, b, h)]
                == [r[k + "_sha"] for k in ("initial", "body", "hand")]
                and row["closure"] == r["closure"]
                and sha(path / "scene.xml") == sha(c / "scene.xml"),
                "regenerated commands",
            )
    record["purpose"].update(
        baseline_paths=[str(PARENT)],
        hypothesis="Transfer 539 sweep16 to unseen SIMPLE faucet recordings, using each episode's own closure and G projection without retuning.",
        planned_changes=[
            "Source episode only, including its scene, initial state, length, root reconstruction, observed pose, finger commands and event. Retain 0404 sweep16 recipe, physical limits, shape checks, G offsets and budget. Clarify offline IK in stage metadata. No controller comparison."
        ],
    )
    record["control"]["stage_interfaces"][0].update(
        ik_used=True,
        target_source="Offline DLS modifies only the source right-arm reference from closure, 16 cm -Y over 40 ticks. Runtime measured quaternion mode0. No IK control fallback.",
    )
    record["pipeline"].update(
        planner_identity_and_prompt_hash="simple_screen.transfer and simple_turn.sweep. No prompt. DLS reference only. G at closure [-4,+9] plus seed XY bias [41,36] mm, 1 cm neighbors. No source token access."
    )
    record["metrics"]["endpoint_error_definition"] = (
        "Moving lever angle rad and final 15 ticks. Original source posture before DLS. Offline target residual in ik.json."
    )

    if any("balance_mode" in r for r in rows):
        if any("right_hand_mix" in r for r in rows):
            require(all("right_hand_mix" in r for r in rows), "mixed hand controls")
            from tools.faucet_hand import match
        elif any(r.get("faucet_holdout") for r in rows):
            from tools.faucet_holdout import match
        else:
            from tools.faucet_center import match

        match(folder, record, files)
        if any("paired_approach_run" in r for r in rows):
            require(
                all(
                    r.get("approach_transfer")
                    and "right_hand_mix" in r
                    and "paired_approach_run" in r
                    for r in rows
                ),
                "mixed hand correction",
            )
        elif any("approach_cm" in r for r in rows):
            require(all("approach_cm" in r for r in rows), "mixed approach")
            if any(r.get("approach_transfer") for r in rows):
                from tools.faucet_transfer import match as check_approach
            elif any("tuck_rad" in r for r in rows):
                require(all("tuck_rad" in r for r in rows), "mixed preparation")
                from tools.faucet_approach import match_tuck as check_approach
            else:
                from tools.faucet_approach import match as check_approach

            check_approach(folder, record, files)
