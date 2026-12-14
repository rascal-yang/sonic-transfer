"""Rank held-out SIMPLE faucet episodes with the Dojo contact-window signature. No mj_step."""

from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json, sys, tempfile, traceback
import numpy as np
import mujoco as mj
from simple_inputs import check, faucet_ids, resolve, PINS, REV
from simple_turn import build, sweep
from dojo_screen import signature, score
from sonic_transfer.common import ROOT, now, read, require, digest, sha, save
from sonic_transfer.source import model
from sonic_transfer.simulation import robot_overlap

PARENT = ROOT / "experiments/2026-12/14/20261214_0404_humano_replay"
SEED = PARENT / "cases/simple_faucet-539-sweep16"
CODE = "simple:faucet"
# Reuse the existing right-hand closure branch. This is the signature type, not the task ID.
CLOSURE_WINDOW = "O03"
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifests/simple_faucet_ranked.json"
EXCLUDED = {539, 540}


@lru_cache(maxsize=1)
def remaining():
    return [k for k in faucet_ids() if k not in EXCLUDED]


def transfer(out, episode):
    meta = check(episode)
    require(
        meta["instruction"] == {"task_index": 6, "task": "turn the faucet"}
        and json.loads(meta["environment_config"])["uid"] == "g1_wholebody_open_faucet_teleop",
        "wrong task",
    )
    prior = read(SEED / "profile.json")
    row, q, b, h = build(out, episode)
    require(
        row["revision"] == prior["revision"] == REV
        and prior["sweep_cm"] == 16
        and prior["contact_bias"] == [0.041, 0.036],
        "recipe drift",
    )
    require(4 <= row["closure"] <= len(h) - 110, "incomplete contact window")
    row.update(contact_bias=prior["contact_bias"], sweep_cm=prior["sweep_cm"], simple_transfer=True)
    row["reference"] += (
        " 0404 sweep16. Fixed XY bias [+41,+36] mm. Offline right wrist DLS -Y 16 cm over 40 ticks at each episode's own right finger closure, then hold."
    )
    b, log = sweep(model(out), b, row)
    save(out / "ik.json", log)
    return row, q, b, h


def one(ep):
    rec = dict(episode=ep, selector=f"simple:faucet-{ep}-transfer", raw_sha=resolve(ep)[3])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            row, q, b, h = transfer(p, ep)
            m = model(p)
            d = mj.MjData(m)
            d.qpos[:] = q
            mj.mj_forward(m, d)
            require(not robot_overlap(m, d), "initial overlap")
            require(
                np.isfinite(q).all() and np.isfinite(b).all() and np.isfinite(h).all(),
                "nonfinite commands",
            )
            t, v = signature(m, CLOSURE_WINDOW, row, p, h)
            rec.update(
                status="eligible",
                cue=t,
                body_sha=digest(b),
                hand_sha=digest(h),
                initial_sha=digest(q),
                scene_sha=sha(p / "scene.xml"),
                **score(v, seed_values()),
            )
    except Exception as exc:
        rec.update(status="technical", reason=str(exc), error=traceback.format_exc())
        if isinstance(exc, ValueError) and str(exc) in {
            "right hand event",
            "initial overlap",
            "incomplete contact window",
        }:
            rec["status"] = "excluded"
            del rec["error"]
    return rec


@lru_cache(maxsize=1)
def seed_values():
    with np.load(SEED / "input.npz") as z:
        return signature(
            model(SEED), CLOSURE_WINDOW, read(SEED / "profile.json"), SEED, z["hands"]
        )[1]


def fingerprints():
    return {
        f.name: sha(f)
        for f in [
            HERE / "simple_inputs.py",
            HERE / "simple_screen.py",
            HERE / "simple_turn.py",
            HERE / "dojo_screen.py",
            HERE / "clearance.py",
            HERE.parent / "multi/sources.py",
            *PINS,
        ]
    }


def prepare(path):
    require(not path.exists(), "manifest already exists")
    start = now()
    prior = read(SEED / "profile.json")
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for v in pool.map(one, remaining()):
            rows.append(v)
            print(v["episode"], v.get("reason", v.get("distance")), flush=True)
    meta = dict(
        started=start,
        ended=now(),
        seed=str(SEED),
        seed_cue=prior["closure"],
        seed_sha=prior["raw_sha"],
        rows=rows,
    )
    with path.open("x") as dest:
        json.dump(
            dict(cohorts={CODE: meta}, fingerprints=fingerprints()), dest, indent=1, allow_nan=False
        )
    print(
        "technical",
        sum(r["status"] == "technical" for r in rows),
        "eligible",
        sum(r["status"] == "eligible" for r in rows),
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else MANIFEST)
