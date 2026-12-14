"""Apply the certified 581 approach to source-ranked faucet demonstrations, without a latent prefix."""

from pathlib import Path
import sys, tempfile, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sonic_transfer.common import ROOT, sha, require, read
from sonic_transfer.source import model
from simple_inputs import check
from dynamics_guard import verify_input
from tools import faucet_holdout as held
from tools import faucet_approach as moves

CODE = "simple:approach"
BASE = ROOT / "experiments/2026-12/14/20261214_0845_humano_replay"
SEED = BASE / "cases/simple_faucet-581-out28"
INDEX = held.INDEX.with_name("simple_approach_ranked.json")


def derive():
    from dojo_batch import ordering

    source = held.validate(read(held.INDEX))
    rows = []
    for rank, src in enumerate(ordering(source), 1):
        ep = src["episode"]
        closure = src["cue"]
        length = check(ep)["length"]
        row = dict(src, selector=f"simple:faucet-{ep}-approach", balanced_rank=rank)
        if not (229 < 65 + closure - 95 and closure + 105 < length + 100):
            row.update(status="excluded", reason="overlapping or incomplete approach and sweep")
        rows.append(row)
    return dict(
        original_sha=sha(held.INDEX),
        anchor_contract=sha(BASE / "contract.sha256"),
        cohorts={
            CODE: dict(seed=str(SEED), seed_sha=read(SEED / "profile.json")["raw_sha"], rows=rows)
        },
    )


def validate(data):
    require(data == derive(), "approach ranking drift")
    return data["cohorts"][CODE]


def build(out, ep):
    row, q, b, h = held.build(out, ep)
    m = model(out)
    lifted, diag = moves.adjusted(m, b, 4, row["closure"])
    body = moves.outward_roll(m, moves.retract(m, lifted, 0.28), 0.28)
    require(
        np.array_equal(body[229:], b[229:]) and np.array_equal(body[:, :22], b[:, :22]),
        "unmodified sweep",
    )
    row.update(
        approach_transfer=True, approach_cm=4, tuck_rad=0.28, outward_rad=0.28, approach_dls=diag
    )
    row["reference"] += (
        " Fixed 581 preparation. Raise both wrist targets 4 cm through cubic nodes 19/57/155/229. Bilateral shoulder pitch +.28 and elbow -.28 rad over 10/33/47/65. Right shoulder roll -.28 rad over 10/33/72/99. No inherited tokens."
    )
    return row, q, body, h


def match(folder, record, files):
    require(all(r.get("approach_transfer") for r in record["cases"]), "mixed transfer")
    prior = read(BASE / "experiment.json")
    pins = read(BASE / "hashes.json")
    audit = read(BASE / "execution_audit.json")
    seed = read(SEED / "profile.json")
    proof = SEED / "try07/replay.json"
    a = read(proof)
    require(
        all(sha(BASE / k) == v for k, v in read(BASE / "contract.sha256").items())
        and audit["passed"]
        and audit["cases"][SEED.name]["selected"] == "try07"
        and a["certified"]
        and a["exact"]
        and all(a["matched"].values())
        and not a["faucet_fidelity"]["flags"]
        and a["integration_sha"] == read(SEED / "try07/result.json")["integration_sha"],
        "581 certification",
    )
    files.extend(
        [
            Path(__file__),
            INDEX,
            proof,
            SEED / "try07/result.json",
            *(
                BASE / k
                for k in (
                    "experiment.json",
                    "hashes.json",
                    "execution_audit.json",
                    "contract.sha256",
                )
            ),
        ]
    )
    here = Path(__file__).resolve().parents[1]
    for f in [
        BASE / "physics.json",
        *(SEED / k for k in (*moves.ASSETS, "input.npz", "profile.json")),
        *(
            here / k
            for k in (
                "dynamics.py",
                "simple_turn.py",
                "clearance.py",
                "gates.py",
                "tools/faucet_center.py",
                "tools/faucet_holdout.py",
                "tools/faucet_approach.py",
                "tools/precision.py",
            )
        ),
    ]:
        verify_input(f, pins, BASE, record, files)
        files.append(f)
    with tempfile.TemporaryDirectory() as tmp, np.load(SEED / "input.npz") as old:
        p = Path(tmp)
        row, q, b, h = build(p, 581)
        require(
            row["approach_dls"] == seed["approach_dls"]
            and all(
                np.array_equal(old[k], v) for k, v in (("body", b), ("initial", q), ("hands", h))
            )
            and all(sha(p / k) == sha(SEED / k) for k in moves.ASSETS),
            "581 reconstruction",
        )
    require(
        all(record[k] == prior[k] for k in ("budget", "runtime"))
        and all(
            record["physics"][k] == prior["physics"][k]
            for k in (
                "acceptance_thresholds",
                "safety_gates",
                "action_permissions",
                "pd_parameters",
            )
        ),
        "581 physics",
    )
    record["metrics"]["approach"] = prior["metrics"]["approach"]
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Also bilateral offline DLS during early approach only. Preparation adds a symmetric shoulder pitch/negative elbow pulse. Early right shoulder roll clearance."
    )
    require(
        record["control"] == prior["control"] and record["metrics"] == prior["metrics"],
        "581 controls",
    )
    eligible = {s["episode"]: s for s in validate(read(INDEX))["rows"] if s["status"] == "eligible"}
    for r in record["cases"]:
        src = eligible[r["episode"]]
        require(
            r["episode"] != 581
            and src["cue"] == r["closure"]
            and src["raw_sha"] == r["raw_sha"]
            and r["hand_sha"] == src["hand_sha"]
            and all(
                r[k] == seed[k]
                for k in (
                    "approach_cm",
                    "tuck_rad",
                    "outward_rad",
                    "sweep_cm",
                    "balance_mode",
                    "right_finger_gain",
                    "contact_bias",
                    "prefix",
                    "tail",
                )
            ),
            "transfer scope",
        )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Does the fixed approach from episode 581 transfer without early table impact or fixture preload?",
        planned_changes=[
            "Source episode only, with its timing, odometry, posture, finger commands, source asset, initial placement and measured G projection. Retain 581 preparation, automatic 7/8 cm sweep origin, 16 cm sweep, .62 hand scaling, G stencil, control, physical and motion gates. Re-encode with measured state. No source tokens."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.faucet_transfer.build with frozen 581 approach and original G. No latent access or prompt."
    )


if __name__ == "__main__":
    data = derive()
    with INDEX.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
