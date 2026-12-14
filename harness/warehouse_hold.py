"""Extend only the stationary endpoint of Dojo I04-2, checking the original horizon."""

from sonic_transfer.common import ROOT, read, require, sha
from warehouse import build as first
import numpy as np

parent = ROOT / "experiments/2026-12/14/20261214_0232_humano_replay"
anchor = parent / "cases/dojo_I04-2"
extra = 30


def build(out):
    r, q, b, h = first(out, 2)
    r.update(
        extra_hold=extra,
        original_ticks=len(h),
        prediction="An extra 0.6s stationary endpoint may permit the 1s terminal speed window to settle while preserving the full source motion and passage.",
    )
    r["reference"] += (
        " Append 30 control ticks of unchanged last reference and hands after the 35-tick hold. Exact original horizon required at each site."
    )
    return (
        r,
        q,
        np.vstack([b, np.tile(b[-1], (extra, 1))]),
        np.vstack([h, np.tile(h[-1], (extra, 1))]),
    )


def freeze(folder, record, files):
    prev = read(parent / "experiment.json")
    for k, h in read(parent / "contract.sha256").items():
        require(sha(parent / k) == h, "baseline")
    frozen = read(parent / "hashes.json")
    files.extend(
        parent / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "physics.json",
        )
    )
    for k in ("reference.npz", "scene.xml", "input.npz", "profile.json"):
        require(sha(anchor / k) == frozen[str(anchor / k)], "anchor")
        files.append(anchor / k)
    files.extend(
        [anchor / "done.json", anchor / "placement.json", *anchor.glob("try*/result.json")]
    )
    (r,) = record["cases"]
    c = folder / "cases" / r["name"]
    require(
        read(parent / "execution_audit.json")["passed"]
        and sha(parent / "physics.json") == frozen[str(parent / "physics.json")]
        and all(prev[k] == record[k] for k in ("control", "budget"))
        and prev["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and prev["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and read(parent / "physics.json")[anchor.name] == read(folder / "physics.json")[c.name]
        and all(sha(anchor / k) == sha(c / k) for k in ("scene.xml", "reference.npz")),
        "hold comparison",
    )
    with np.load(anchor / "input.npz") as z, np.load(c / "input.npz") as y:
        require(
            np.array_equal(y["initial"], z["initial"])
            and r["raw_sha"] == read(anchor / "profile.json")["raw_sha"]
            and r["tail"] == 65
            and r["original_ticks"] == len(z["hands"]),
            "source pairing",
        )
        for k in ("body", "hands"):
            require(
                np.array_equal(y[k][:-extra], z[k]) and (y[k][-extra:] == z[k][-1]).all(),
                "hold extent",
            )
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=r["prediction"],
        planned_changes=[
            "Only duration of constant pose/hand target at endpoint. 35 to 65 ticks, additional 120 physics steps per attempt. Use unchanged source window and same XY sequence. Check original-horizon control, integration, trace, and hand hashes per attempted site before certification. Additional handle diagnostics. Compare original and extended terminal windows separately."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = "warehouse_hold.build, no prompt"


def verify(k, row, a):
    old = read(anchor / f"try{k:02}/result.json")
    common = a["original_horizon"]
    require(
        all(
            common[j] == old[j]
            for j in ("integration_sha", "motor_sha", "trace_sha", "hand_sha", "token_sha", "steps")
        ),
        "original execution differs",
    )
    require(row["original_ticks"] == old["frames"], "original horizon")
    if k == 0:
        return read(anchor / "placement.json")["offsets"][1:]
