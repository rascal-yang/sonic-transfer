"""Bounded reset-only retry for a clean I04 crossing with excessive handle load."""

from pathlib import Path
from tools.door_fingers import build as direct, BASE
from sonic_transfer.common import read, sha, require

PARENTS = {
    80: "20261214_1005_humano_replay_02",
    65: "20261214_1005_humano_replay",
    50: "20261214_0704_humano_replay",
}


def parent(pct):
    return BASE.with_name(PARENTS[pct]) / "cases" / f"dojo_I04-49-fingers{pct}"


def sites():
    return [
        [x / 1000, y / 1000]
        for x, y in [
            (0, -3),
            (0, -6),
            (-3, 0),
            (3, 0),
            (-3, -3),
            (3, -3),
            (0, 3),
            (-6, 0),
            (6, 0),
            (0, -10),
            (-6, -6),
            (6, -6),
            (0, 6),
        ]
    ]


def build(out, pct):
    r, q, b, h = direct(out, 49, pct)
    r["door_local"] = dict(weight=pct, sites=sites(), anchor=str(parent(pct)))
    return r, q, b, h


def freeze(folder, record, files):
    require(len(record["cases"]) == 1, "local only")
    r = record["cases"][0]
    t = r["door_local"]
    p = parent(t["weight"])
    c = folder / "cases" / r["name"]
    root = p.parents[1]
    for k, v in read(root / "contract.sha256").items():
        require(sha(root / k) == v, "local contract")
    spec = read(c / "profile.json")
    prev = read(root / "experiment.json")
    pins = read(root / "hashes.json")
    evidence = p / "try00/result.json"
    a = read(evidence)
    require(
        a["physical"]
        and a["flags"] == ["grip_peak"]
        and not a["door_fidelity"]["flags"]
        and not a["warehouse"]["warnings"]
        and not a["accepted"]
        and read(root / "execution_audit.json")["passed"],
        "direct load",
    )
    require(
        t["sites"] == sites()
        and t["anchor"] == str(p)
        and all(prev[k] == record[k] for k in ("runtime", "budget", "control", "metrics"))
        and read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name]
        and all(
            v == spec[k]
            for k, v in read(p / "profile.json").items()
            if k not in ("planning_s", "name")
        ),
        "reset only",
    )
    for k in ("input.npz", "reference.npz", "scene.xml"):
        require(sha(c / k) == sha(p / k) == pins[str(p / k)], k)
        files.append(p / k)
    from dynamics_guard import verify_input

    verify_input(Path(__file__).parent / "dynamics.py", pins, root, record, files)
    for k in (
        "warehouse.py",
        "gates.py",
        "tools/review_warehouse.py",
        "tools/precision.py",
    ):
        f = Path(__file__).parent / k
        require(sha(f) == pins[str(f)], k)
    files.extend(
        [
            p / "profile.json",
            evidence,
            *(
                root / k
                for k in (
                    "contract.sha256",
                    "hashes.json",
                    "experiment.json",
                    "execution_audit.json",
                    "physics.json",
                )
            ),
        ]
    )
    record["purpose"].update(
        baseline_paths=[str(p)],
        hypothesis="Near the successful direct crossing, a millimetric shift of the robot reset can reduce handle load without losing finger alignment or full passage.",
        planned_changes=[
            "Only retry XY offsets (door_local.sites in metres supersede transfer_sites). Regenerate direct mode0 commands, match direct execution hashes before retries. Fixed generated commands and unchanged physical, fidelity and handle phase requirements."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] += ", door_local.sites"


def verify(row, a):
    prev = read(parent(row["door_local"]["weight"]) / "try00/result.json")
    require(
        all(
            prev[k] == a[k]
            for k in (
                "initial_sha",
                "hand_sha",
                "token_sha",
                "integration_sha",
                "force_sha",
                "motor_sha",
                "velocity_sha",
                "trace_sha",
                "steps",
                "warehouse",
                "flags",
                "door_fidelity",
                "handle_phase",
            )
        ),
        "local direct drift",
    )
