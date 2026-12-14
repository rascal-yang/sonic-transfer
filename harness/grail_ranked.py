"""Guard 0353 out24 transfers. Only the recording and its own layout change."""

from grail_screen import PARENT, SEED, GEOMETRY, HERE, read, sha, require, model, transfer, sources
from pathlib import Path
import tempfile, numpy as np
from sonic_transfer.common import digest


def freeze(folder, record, files):
    for k, h in read(PARENT / "contract.sha256").items():
        require(sha(PARENT / k) == h, "GRAIL contract drift")
    old = read(PARENT / "experiment.json")
    audit = read(PARENT / "execution_audit.json")
    frozen = read(PARENT / "hashes.json")
    cert = read(SEED / "try01/replay.json")
    require(
        audit["passed"]
        and audit["cases"][SEED.name]["selected"] == "try01"
        and cert["certified"]
        and all(cert["matched"].values())
        and cert["integration_sha"] == read(SEED / "try01/result.json")["integration_sha"],
        "GRAIL proof",
    )
    files.extend(
        PARENT / f
        for f in (
            "runtime.json",
            "experiment.json",
            "contract.sha256",
            "execution_audit.json",
            "hashes.json",
        )
    )
    files.extend(
        [
            GEOMETRY,
            HERE / "tools/grail_geometry.py",
            SEED / "try01/replay.json",
            SEED / "try01/result.json",
        ]
    )
    for path in [
        PARENT / "physics.json",
        *[
            SEED / k
            for k in (
                "input.npz",
                "scene.xml",
                "reference.npz",
                "profile.json",
                "static_contact.json",
            )
        ],
    ]:
        require(sha(path) == frozen[str(path)], "seed drift")
        files.append(path)
    require(
        all(old[k] == record[k] for k in ("control", "runtime", "budget"))
        and all(
            old["physics"][k] == record["physics"][k]
            for k in ("pd_parameters", "acceptance_thresholds")
        ),
        "seed settings",
    )
    prior = read(SEED / "profile.json")
    from tools.grail_shoulder import build

    with tempfile.TemporaryDirectory() as td, np.load(SEED / "input.npz") as z:
        p = Path(td)
        _, q, b, h = build(p, prior["source_key"], 24)
        require(
            sha(p / "scene.xml") == sha(SEED / "scene.xml")
            and all(
                np.array_equal(z[k], v) for k, v in [("body", b), ("initial", q), ("hands", h)]
            ),
            "seed reconstruction",
        )
    rows = record["cases"]
    require(len({r["raw_sha"] for r in rows}) == len(rows), "duplicate")
    for row in rows:
        key = row["source_key"]
        case = folder / "cases" / row["name"]
        src = sources()[key]
        require(
            row["grail_ranked"]
            and src["status"] == "ready"
            and row["raw_sha"] == src["raw_sha"] != prior["raw_sha"]
            and all(
                row[k] == prior[k]
                for k in (
                    "source",
                    "revision",
                    "task",
                    "lane",
                    "target",
                    "side",
                    "roll_prep",
                    "start_y",
                    "bend",
                    "ramp_ticks",
                    "closure_gain",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                )
            ),
            "recipe drift",
        )
        m = model(case)
        require(m.opt.timestep == 0.005 and m.body("payload").mass[0] == 0.1, "physics")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            r, q, b, h = transfer(path, key)
            require(
                sha(path / "scene.xml") == sha(case / "scene.xml")
                and all(
                    digest(v) == row[k + "_sha"]
                    for k, v in [("initial", q), ("body", b), ("hand", h)]
                )
                and row["closure"] == r["closure"],
                "source reconstruction",
            )
    record["purpose"].update(
        baseline_paths=[str(PARENT)],
        hypothesis="Transfer certified 0353 out24 to unseen bottle meshes using the unchanged seed recipe.",
        planned_changes=[
            "Source only, including initial body state, mesh, table, cue, observed pose, hand events, target height and axis. Keep +6 cm Y, elbow -1 rad, roll -.24 rad, .75 closure over 12 ticks, same G, control and gates. No controller comparison."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_screen.transfer: phase-ranked measured body and hand, no source latent. G recomputed at closure on current execution. No IK or fallback."
    )
