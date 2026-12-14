"""Test earlier vertical wrist motion on one measured marker closure. No time warp or PD override."""

from pathlib import Path
import numpy as np
from clearance import vertical
from sonic_transfer.common import require, ROOT, read, sha, digest
from sonic_transfer.source import model

anchor = ROOT / "experiments/2026-12/14/20261214_0027_humano_replay"


def advance(m, body, cue, cm):
    n = len(body)
    k = cue + 65
    require(cm in (3, 5, 7) and n - 1 > k + 130, "lift envelope")
    knots = {
        "left": [(0, 0), (n - 1, 0)],
        "right": [
            (0, 0),
            (k + 32, 0),
            (k + 69, cm * 0.01),
            (k + 93, cm * 0.01),
            (k + 130, 0),
            (n - 1, 0),
        ],
    }
    out, audit = vertical(m, body, knots, direction=np.array([0.0, 0.0, 1.0]))
    require(
        np.array_equal(out[:, :29], body[:, :29])
        and np.array_equal(out[: k + 33], body[: k + 33])
        and np.array_equal(out[k + 130 :], body[k + 130 :]),
        "IK scope",
    )
    return out, audit


def check(folder, rows, record, files):
    require(len(rows) == len(record["cases"]), "separate IK")
    if all(r.get("axial") for r in rows):
        return axial_check(folder, rows, record, files)
    require(not any(r.get("axial") for r in rows), "axial scope")
    if any("hold_delay" in r for r in rows):
        return check_hold(folder, rows, record, files)
    for file, h in read(anchor / "contract.sha256").items():
        require(sha(anchor / file) == h, "IK anchor")
    base = read(anchor / "experiment.json")
    hashes = read(anchor / "hashes.json")
    require(
        read(anchor / "execution_audit.json")["passed"]
        and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["control"] == record["control"]
        and base["budget"] == record["budget"]
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "configuration",
    )
    files.extend(
        anchor / k
        for k in (
            "experiment.json",
            "physics.json",
            "contract.sha256",
            "hashes.json",
            "execution_audit.json",
        )
    )
    require(sha(anchor / "physics.json") == hashes[str(anchor / "physics.json")], "physics")
    for r in rows:
        name = r["name"]
        parent = anchor / "cases" / (name.split("-rise")[0] + "-h50")
        cur = folder / "cases" / name
        for f in ("input.npz", "scene.xml", "reference.npz", "profile.json"):
            require(sha(parent / f) == hashes[str(parent / f)], "IK anchor input")
            files.append(parent / f)
        old = read(parent / "profile.json")
        require(
            all(
                r[k] == old[k]
                for k in (
                    "raw_sha",
                    "hand_sha",
                    "episode",
                    "initial_sha",
                    "closure",
                    "prefix",
                    "tail",
                    "ticks",
                )
            )
            and read(folder / "physics.json")[name] == read(anchor / "physics.json")[parent.name]
            and sha(cur / "scene.xml") == sha(parent / "scene.xml"),
            "IK invariant",
        )
        with (
            np.load(parent / "input.npz") as z,
            np.load(cur / "reference.npz") as ref,
            np.load(parent / "reference.npz") as origin,
        ):
            b, audit = advance(model(cur), z["body"], r["closure"], r["rise_cm"])
            require(
                digest(b) == r["body_sha"] != old["body_sha"]
                and all(np.array_equal(origin[k], ref[k]) for k in origin),
                "IK replay",
            )
    record["purpose"]["baseline_paths"].append(str(anchor))
    record["purpose"]["planned_changes"] = [
        "Only earlier right wrist elevation via bounded offline IK on the H50 body, cm by profile. Preserve wrist rotation target, "
        "other body references and every finger command. No extra thumb or hold variants. "
        "Full mode0 then G on marker XY only, recalculated from actual fingers, exact command and quality requirements unchanged."
    ]
    record["control"]["stage_interfaces"][0].update(
        ik_used=True,
        target_source="Source pose plus offline right wrist IK only. Encode using measured quaternion. No direct motor override.",
    )
    record["metrics"]["endpoint_error_definition"] = (
        "Unmodified source pose and full tape tracking as before. Offline IK peak positional and orientation residual in profile. Physical end in gates.py."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools/lift_ik.py + clearance.py, no prompt"
    )


def check_hold(folder, rows, record, files):
    from dojo_lift import hold

    parent = ROOT / "experiments/2026-12/14/20261214_0038_humano_replay"
    for k, v in read(parent / "contract.sha256").items():
        require(sha(parent / k) == v, "anchor drift")
    base = read(parent / "experiment.json")
    hashes = read(parent / "hashes.json")
    files.extend(
        parent / k
        for k in [
            "experiment.json",
            "hashes.json",
            "physics.json",
            "contract.sha256",
            "execution_audit.json",
        ]
    )
    require(
        read(parent / "execution_audit.json")["passed"]
        and sha(parent / "physics.json") == hashes[str(parent / "physics.json")]
        and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and base["budget"] == record["budget"]
        and base["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "marker control",
    )
    require(
        base["control"]["stage_interfaces"][0]["ik_used"]
        and base["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:],
        "offline IK",
    )
    record["control"] = base["control"]
    record["metrics"] = base["metrics"]
    for r in rows:
        require(r["episode"] == 2 and r["rise_cm"] == 7 and "hold_delay" in r, "hold scope")
        c = parent / "cases" / "dojo_O03-2-rise7"
        for f in ["input.npz", "reference.npz", "profile.json", "scene.xml"]:
            require(sha(c / f) == hashes[str(c / f)], "anchor input")
            files.append(c / f)
        new = folder / "cases" / r["name"]
        old = read(c / "profile.json")
        require(
            all(
                r[k] == old[k]
                for k in [
                    "episode",
                    "raw_sha",
                    "body_sha",
                    "closure",
                    "initial_sha",
                    "ticks",
                    "prefix",
                    "tail",
                    "rise_cm",
                ]
            )
            and sha(c / "scene.xml") == sha(new / "scene.xml")
            and read(parent / "physics.json")[c.name] == read(folder / "physics.json")[new.name],
            "lift invariant",
        )
        with (
            np.load(c / "input.npz") as z,
            np.load(c / "reference.npz") as origin,
            np.load(new / "reference.npz") as ref,
        ):
            require(
                digest(hold(z["hands"], r["closure"], r["hold_delay"]))
                == r["hand_sha"]
                != old["hand_sha"]
                and all(np.array_equal(ref[k], origin[k]) for k in origin),
                "hand or reference",
            )
    record["purpose"]["baseline_paths"].append(str(parent))
    record["purpose"]["planned_changes"] = [
        "Only stop right hand closure at the indicated delay vs 20261214_0038 rise7. Keep exact same IK-adjusted body, clock, gates, control and budget. Recompute G with fixed newly encoded commands per motion."
    ]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools/lift_ik.py with dojo_lift.hold, no prompt"
    )


# Same frozen center and tape, unused sites near the +Y end of the previous stencil.
AXIAL = [
    (0, 3),
    (1, 2),
    (-1, 2),
    (1, 3),
    (-1, 3),
    (0, 4),
    (1, 4),
    (-1, 4),
    (2, 2),
    (-2, 2),
    (2, 3),
    (-2, 3),
    (0, 5),
]


def axial_check(folder, rows, record, files):
    root = ROOT / "experiments/2026-12/14/20261214_0041_humano_replay"
    for file, h in read(root / "contract.sha256").items():
        require(sha(root / file) == h, "axial contract")
    meta = read(root / "experiment.json")
    hashes = read(root / "hashes.json")
    require(
        len(rows) == len(record["cases"])
        and read(root / "execution_audit.json")["passed"]
        and sha(root / "physics.json") == hashes[str(root / "physics.json")]
        and meta["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and meta["budget"] == record["budget"]
        and meta["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "axial control",
    )
    files.extend(
        root / f
        for f in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "physics.json",
            "execution_audit.json",
        )
    )
    for r in rows:
        old = root / "cases" / r["name"].removesuffix("-axial")
        cur = folder / "cases" / r["name"]
        for f in ("profile.json", "input.npz", "scene.xml", "reference.npz"):
            require(sha(old / f) == hashes[str(old / f)], "axial input")
            files.append(old / f)
        files.extend([old / "try00/result.json", old / "placement.json", old / "done.json"])
        prev = read(old / "profile.json")
        require(
            not read(old / "done.json")["selected"]
            and all(
                prev[k] == r[k]
                for k in (
                    "raw_sha",
                    "hand_sha",
                    "body_sha",
                    "initial_sha",
                    "closure",
                    "rise_cm",
                    "hold_delay",
                    "ticks",
                )
            )
            and sha(old / "scene.xml") == sha(cur / "scene.xml")
            and read(root / "physics.json")[old.name] == read(folder / "physics.json")[cur.name],
            "axial baseline",
        )
        with np.load(old / "reference.npz") as z, np.load(cur / "reference.npz") as q:
            require(all(np.array_equal(z[k], q[k]) for k in z), "source")
    record["metrics"] = meta["metrics"]
    record["control"] = meta["control"]
    record["purpose"]["baseline_paths"].append(str(root))
    record["purpose"]["planned_changes"] = [
        f"Only G XY continuation near axial +Y sites, offsets cm from measured center {AXIAL}. Reconstruct the missing failed tape using direct mode0 and verify hashes against 0041 before new XY trials. Same hand and IK body, original source gates. Extra search budget, no rate comparison."
    ]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools/lift_ik.py, clearance.py, dojo_lift.py, no prompt"
    )


def extend(case, delta, actual):
    old = (
        ROOT
        / "experiments/2026-12/14/20261214_0041_humano_replay/cases"
        / case.name.removesuffix("-axial")
    )
    prev = read(old / "try00/result.json")
    require(
        all(
            prev[k] == actual[k]
            for k in ("token_sha", "hand_sha", "motor_sha", "trace_sha", "integration_sha", "steps")
        ),
        "reconstruction",
    )
    previous = np.array(read(old / "placement.json")["offsets"])
    candidates = delta + np.array(AXIAL) * 0.01
    require(
        np.array_equal(delta, previous[1])
        and len(set(AXIAL)) == 13
        and np.linalg.norm(candidates[:, None] - previous, axis=2).min() > 0.0099,
        "site reuse",
    )
    return candidates.tolist()
