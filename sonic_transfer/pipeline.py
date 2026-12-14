"""One episode per process. Calibration traces are held in memory only."""

import subprocess
import sys
import time

import mujoco as mj
import numpy as np

from .common import digest, norm, now, read, require, save, sha
from .evidence import FILES, compare
from .planning import (
    ROLLS,
    calibrated_initial,
    clearance,
    close_hand,
    correction,
    placements,
    tighten,
)
from .quality import assess
from .records import verify_contract
from .simulation import robot_overlap, simulate, tracking
from .source import model


def replay(path):
    verify_contract(path.parents[2])
    m = model(path.parent)
    with np.load(path / "commands.npz", allow_pickle=False) as z:
        a, trace = simulate(m, z["initial"], z["hands"], tape=z["tokens"])
    assess(m, a, trace)
    a["matched"] = compare(a, read(path / "result.json"))
    a["certified"] = bool(a["accepted"] and all(a["matched"].values()))
    save(path / "replay.json", a)
    require(a["certified"], "Independent replay diverged")


def execute_case(case, rounds):
    started = now()
    start = time.monotonic()
    close = read(case / "source.json")["close"]
    data = dict(np.load(case / "input.npz"))
    m = model(case)
    original = data["initial"]
    history = []

    def attempt(name, q, pose, hands, plan, tape=None):
        path = case / name
        path.mkdir()
        save(
            path / "plan.json",
            dict(**plan, initial=q, body_sha=digest(pose), hand_sha=digest(hands)),
        )
        a, r = simulate(m, q, hands, body=pose if tape is None else None, tape=tape)
        if tape is not None:
            require(a["token_sha"] == digest(tape[: a["frames"]]), "G changed commands")
        a["tracking"] = tracking(m, data, pose, r)
        if plan["stage"] == "calibration":
            a.update(reason="calibration only", eligible=False)
        else:
            assess(m, a, r)
        save(path / "result.json", a)
        history.append(name)
        print(case.name, name, a["reason"], flush=True)
        if a.get("accepted"):
            np.savez_compressed(path / "commands.npz", initial=q, hands=hands, tokens=r["tokens"])
            np.savez_compressed(
                path / "evidence.npz", body=pose, **{k: v for k, v in r.items() if k != "tokens"}
            )
            subprocess.run(
                [sys.executable, "-B", "-m", "sonic_transfer", "_replay", str(path)], check=True
            )
        return a, r

    def finish(reason, selected=None):
        save(
            case / "done.json",
            dict(
                started_at=started,
                ended_at=now(),
                wall_s=time.monotonic() - start,
                history=history,
                reason=reason,
                selected=selected,
            ),
        )

    # 1307 fixed-pose feedback. Only the selected calibration path is reconstructed.
    body = data["body"]
    trace = None
    for step in range(rounds + 1):
        plan = {}
        if step:
            body, plan = correction(m, original, body, trace, step, close)
        a, trace = attempt(
            f"dls{step}",
            original,
            body,
            data["hands"],
            dict(stage="calibration", round=step, **plan),
        )
        if a["status"] != "complete":
            return finish("incomplete calibration")
    q = calibrated_initial(original, trace, close)
    h = close_hand(data["hands"], close)
    a, template = attempt("template", q, body, h, dict(stage="calibration", seed="G6"))
    if a["status"] != "complete":
        return finish("incomplete template")
    # 1317: a new online encoding for each clearance. G decodes the same tape.
    hands = tighten(h, close)
    for stage, roll in enumerate(ROLLS):
        name = f"s{stage}_fixed"
        pose = clearance(body, roll)
        a, ref = attempt(name, q, pose, hands, dict(stage="online", shoulder_roll=roll))
        if a["accepted"]:
            return finish("certified", name)
        if a["status"] != "complete":
            return finish(a["status"])
        xy = placements(q, original, close, template["wrist"], ref["wrist"])
        save(case / name / "projection.json", dict(xy=xy, anchor=65 + close + 5))
        for index, point in enumerate(xy):
            candidate = f"s{stage}_G{index:02d}"
            alt = q.copy()
            alt[50:52] = point
            d = mj.MjData(m)
            d.qpos[:] = alt
            mj.mj_forward(m, d)
            if norm(point - q[50:52]) < 1e-7 or robot_overlap(m, d):
                save(
                    case / (candidate + "_skipped.json"),
                    dict(
                        xy=point,
                        reason="duplicate" if norm(point - q[50:52]) < 1e-7 else "robot overlap",
                    ),
                )
                continue
            a, _ = attempt(
                candidate,
                alt,
                pose,
                hands,
                dict(stage="G", parent=name, offset=point - q[50:52]),
                ref["tokens"],
            )
            if a["accepted"]:
                return finish("certified", candidate)
    return finish("search exhausted")


def index_candidate(case):
    name = read(case / "done.json")["selected"]
    if not name:
        return None
    p = case / name
    require(read(p / "replay.json")["certified"], "No certificate")
    q = np.array(read(p / "plan.json")["initial"])
    q0 = np.array(read(case / "source.json")["initial"])
    return dict(
        path=str(p),
        episode=int(case.name),
        files={k: sha(p / k) for k in FILES},
        shift_m=q[50:52] - q0[50:52],
    )
