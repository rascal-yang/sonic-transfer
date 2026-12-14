"""Apply the frozen 0520 wrist-origin rule directly to ranked, unplayed faucet episodes."""

from pathlib import Path
import sys, json, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simple_screen import MANIFEST
from simple_batch import validate_manifest
from sonic_transfer.common import ROOT, read, require, sha, digest
import numpy as np

CODE = "simple:balanced"
BASE = ROOT / "experiments/2026-12/14/20261214_0520_humano_replay"
ANCHOR = BASE / "cases/simple_faucet-554-centerauto"
HISTORY = [BASE.with_name(f"20261214_{k}_humano_replay") for k in ("0417", "0515")]
INDEX = MANIFEST.with_name("simple_center_ranked.json")


def derive():
    from dojo_batch import ordering

    source = validate_manifest(read(MANIFEST))
    previous = []
    for p in HISTORY:
        audit = read(p / "execution_audit.json")
        require(
            audit["passed"] and sha(p / "selection.json") == sha(MANIFEST), "unverified selection"
        )
        for k, h in read(p / "contract.sha256").items():
            require(sha(p / k) == h, "selection contract")
        previous.extend(r["raw_sha"] for r in read(p / "experiment.json")["cases"])
    ranked = ordering(source)
    require(previous == [r["raw_sha"] for r in ranked[:20]], "unexpected held-out split")
    rows = []
    for rank, r in enumerate(ranked[20:], 21):
        row = dict(r, selector=f"simple:faucet-{r['episode']}-balanced", original_rank=rank)
        row["unshifted_sha"] = row.pop("body_sha")
        rows.append(row)
    return dict(
        original_sha=sha(MANIFEST),
        anchor_contract=sha(BASE / "contract.sha256"),
        cohorts={
            CODE: dict(
                seed=str(ANCHOR), seed_sha=read(ANCHOR / "profile.json")["raw_sha"], rows=rows
            )
        },
    )


def validate(data):
    require(data == derive(), "balanced ranking drift")
    return data["cohorts"][CODE]


def build(out, ep):
    from tools.faucet_center import prepared

    (src,) = [r for r in validate(read(INDEX))["rows"] if r["episode"] == ep]
    row, q, b, h = prepared(out, ep, "auto", src)
    row.update(
        faucet_holdout=True, unshifted_sha=src["unshifted_sha"], original_rank=src["original_rank"]
    )
    return row, q, b, h


def match(folder, record, files):
    from tools.faucet_center import prepared

    rows = record["cases"]
    require(
        all(r.get("faucet_holdout") and r["balance_mode"] == "auto" for r in rows), "mixed cohorts"
    )
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "0520 contract")
    prior = read(BASE / "experiment.json")
    cert = read(ANCHOR / "try01/replay.json")
    require(
        read(BASE / "execution_audit.json")["passed"]
        and cert["certified"]
        and all(cert["matched"].values())
        and not cert["faucet_fidelity"]["flags"],
        "anchor proof",
    )
    hashes = read(BASE / "hashes.json")
    files.extend(
        BASE / k
        for k in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
    )
    files.extend([ANCHOR / "try01/replay.json", MANIFEST, INDEX])
    for f in [
        ANCHOR / k for k in ("profile.json", "input.npz", "scene.xml", "reference.npz", "ik.json")
    ]:
        require(sha(f) == hashes[str(f)], "0520 frozen input")
        files.append(f)
    with tempfile.TemporaryDirectory() as tmp, np.load(ANCHOR / "input.npz") as z:
        p = Path(tmp)
        r, q, b, h = prepared(p, 554, "auto")
        require(
            r["balance_cm"] == 7
            and all(np.array_equal(z[k], v) for k, v in [("initial", q), ("body", b), ("hands", h)])
            and sha(p / "scene.xml") == sha(ANCHOR / "scene.xml"),
            "0520 reproduction",
        )
    require(
        all(prior[k] == record[k] for k in ("metrics", "budget", "runtime"))
        and prior["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and prior["physics"]["pd_parameters"] == record["physics"]["pd_parameters"]
        and prior["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "centered controls",
    )
    record["control"] = prior["control"]
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Apply the unchanged 0520 automatic sweep centering rule to held-out source demonstrations.",
        planned_changes=[
            "Only source episode and its scene, initial state, timing, joints, finger commands, cue and measured G projection. Same pre-shift selection (7 or 8 cm from original pose), 16 cm sweep, .62 finger gain, G bias, physics, motion and task gates. Reconstruct 0520 source 554. No previous physics on the new source required."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.faucet_holdout.build with tools.faucet_center.prepared. Selection uses source kinematics only. No historical latent or prompt."
    )
    files.extend(
        Path(__file__).with_name(k)
        for k in ("precision.py", "training.py", "dataset.py", "review_washer.py")
    )


if __name__ == "__main__":
    data = derive()
    with INDEX.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
    print(len(data["cohorts"][CODE]["rows"]), INDEX)
