"""Paired H04 recovery for a single failure class, with no episode-specific gains."""

from pathlib import Path
import numpy as np
from sonic_transfer.common import ROOT, read, require, sha, digest

baseline = ROOT / "experiments/2026-12/14/20261214_0002_humano_replay"
cause = {"hand_rad", "grip_peak"}


def eligible(results):
    return not any(a["accepted"] for a in results) and any(
        a["physical"] and a["flags"] and set(a["flags"]) <= cause for a in results
    )


def recover(hands, measured):
    require(
        hands.shape == (len(measured) + 100, 14)
        and measured.shape == (len(hands) - 100, 14)
        and np.isfinite(measured).all()
        and np.isfinite(hands).all(),
        "H04 finger input",
    )
    # Source has measured joints at 50 Hz. Blend only in the source window, without time shifting.
    out = hands.copy()
    out[65:-35, 7:] = 0.5 * (measured[:, 7:] + hands[65:-35, 7:])
    return out


def cohort():
    audit = read(baseline / "execution_audit.json")
    require(audit["passed"], "baseline audit")
    for k, done in audit["cases"].items():
        case = baseline / "cases" / k
        rows = [read(f) for f in sorted(case.glob("try*/result.json"))]
        require(
            len(rows) == done["attempts"] and read(case / "done.json") == done, "baseline coverage"
        )
        if not done["selected"] and eligible(rows):
            yield k


def matched(folder, record, files):
    selected = [r for r in record["cases"] if r.get("hand_recovery")]
    if not selected:
        return
    require(len(selected) == len(record["cases"]), "separate measured hand control")
    allowed = set(cohort())
    for file, h in read(baseline / "contract.sha256").items():
        require(sha(baseline / file) == h, "H04 contract")
    hashes = read(baseline / "hashes.json")
    files.extend(
        baseline / k
        for k in (
            "contract.sha256",
            "hashes.json",
            "experiment.json",
            "execution_audit.json",
            "physics.json",
        )
    )
    prior = read(baseline / "experiment.json")
    require(
        prior["control"] == record["control"]
        and prior["budget"] == record["budget"]
        and prior["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and prior["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and sha(baseline / "physics.json") == hashes[str(baseline / "physics.json")],
        "H04 settings",
    )
    phys = read(baseline / "physics.json")
    new = read(folder / "physics.json")
    for r in selected:
        k = r["name"].removesuffix("-h50")
        require(k in allowed and r["hand_recovery"] == 0.5, "H04 eligibility")
        parent = baseline / "cases" / k
        case = folder / "cases" / r["name"]
        for p in [
            parent / name for name in ("input.npz", "reference.npz", "profile.json", "scene.xml")
        ]:
            require(sha(p) == hashes[str(p)], "H04 paired input drift")
            files.append(p)
        files.extend(sorted(parent.glob("try*/result.json")))
        files.append(parent / "done.json")
        meta = read(parent / "profile.json")
        require(
            phys[k] == new[r["name"]]
            and all(
                r[field] == meta[field]
                for field in (
                    "episode",
                    "raw_sha",
                    "body_sha",
                    "initial_sha",
                    "ticks",
                    "revision",
                    "task",
                    "prefix",
                    "tail",
                )
            )
            and sha(case / "scene.xml") == sha(parent / "scene.xml"),
            "H04 unintended change",
        )
        with (
            np.load(parent / "input.npz") as old,
            np.load(parent / "reference.npz") as ref,
            np.load(case / "reference.npz") as comp,
        ):
            require(
                all(np.array_equal(comp[key], ref[key]) for key in ("pose", "measured"))
                and r["hand_sha"] == digest(recover(old["hands"], ref["measured"]))
                and r["hand_sha"] != meta["hand_sha"],
                "H04 paired commands",
            )
    record["purpose"]["baseline_paths"].append(str(baseline))
    record["purpose"]["planned_changes"] = [
        "Relative to each corresponding H04 case of 20261214_0002_humano_replay only change "
        "right hand targets in the original demonstration window to 50% action + 50% measured "
        "finger angles at the same tick. Keep left hand and preparation and hold unchanged. "
        "Regenerate online SONIC tokens and estimate new robot XY from the measured hand. "
        "Within each G search keep the generated tape and hands fixed. "
        "Only previously uncertified cases with physical success rejected solely for hand "
        "deformation or grip force are eligible. No claim about unconditional success rate."
    ]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "adapters.py + tools/washer.py, fixed 0.5, no prompt"
    )


if __name__ == "__main__":
    import argparse, subprocess

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Launch the frozen recovery selection")
    args = parser.parse_args()
    ids = [k.replace("dojo_", "dojo:") + "-h50" for k in cohort()]
    print(" ".join(ids), flush=True)
    if args.run and ids:
        subprocess.run(
            [str(Path(__file__).resolve().parents[1] / "flywheel"), "run", *ids], check=True
        )
