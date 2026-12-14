"""Source-only preflight and phase ranking for fixed Dojo recipes. No stepping or token access."""

import tempfile, traceback
from pathlib import Path
import numpy as np
import mujoco as mj
from adapters import F, HERE, model, landmarks
from sonic_transfer.common import ROOT, now, read, require, sha, digest
from sonic_transfer.simulation import robot_overlap

WARE = ROOT / "experiments/2026-12/14/20261214_0234_humano_replay/cases/dojo_I04-0-reset"
START = {"O03": 16, "H01": 16, "I04": 12}


def door(out, ep):
    from warehouse import build

    row, q, b, h = build(out, ep)
    row.update(
        transfer_sites=read(WARE / "placement.json")["offsets"][1:],
        prediction="Test frozen handle alignment and the same door reset stencil on a new source. Require hand engagement during recorded closure, complete entry and a settled terminal pose.",
    )
    return row, q, b, h


def recipe(code):
    from carton_transfer import transfer, template
    from marker_transfer import gentle, gentle_seed

    return {
        "O03": (gentle, gentle_seed, "gentle"),
        "H01": (transfer, template, "transfer"),
        "I04": (door, WARE, "transfer"),
    }[code]


def signature(m, code, row, path, hands):
    with np.load(path / "reference.npz") as data:
        p, f = data["pose"], data["measured"]
    require(len(p) == len(hands) - 100 and f.shape == (len(p), 14), "source clock")
    if code == "O03":
        t = row["closure"]
    elif code == "H01":
        t = row["offline_ik"]["last_low"] - 65
    else:
        t = row["alignment"]["source_tick"]
        require(
            np.count_nonzero(
                (hands[65:-35, [10, 12]].mean(1) > 0.5) & (f[:, [10, 12]].mean(1) > 0.4)
            )
            >= 2,
            "missing handle grip",
        )
    require(0 <= t < len(p), "source event")
    # Relative to pelvis XY at cue, retaining world height and motion towards target.
    i = np.clip(t + np.arange(-50, 101, 10), 0, len(p) - 1)
    pos = landmarks(m, p[i], f[i])
    pos[:, :, :, :2] -= p[t, :2]
    if code != "H01":
        pos = pos[:, 1:]
        f = f[:, 7:]
    return int(t), [pos, f[i], p[i, 7:], p[-1, :2] - p[t, :2]]


def score(x, seed):
    parts = [
        float(np.sqrt(np.mean(((u - v) / s) ** 2)))
        for u, v, s in zip(x, seed, [0.05, 0.3, 0.3, 0.35], strict=True)
    ]
    require(np.isfinite(parts).all(), "invalid landmarks")
    return dict(distance=float(np.dot(parts, [0.5, 0.2, 0.2, 0.1])), components=parts)


def screen(code):
    stamp = now()
    build, base, suffix = recipe(code)
    prior = read(base / "profile.json")
    with np.load(base / "input.npz") as data:
        cue, ref = signature(model(base), code, prior, base, data["hands"])
    rows = []
    for ep in range(START[code], 50):
        raw = F / "dojo" / code / f"episode_{ep:06}.parquet"
        one = dict(episode=ep, selector=f"dojo:{code}-{ep}-{suffix}", raw_sha=sha(raw))
        rows.append(one)
        try:
            with tempfile.TemporaryDirectory() as td:
                path = Path(td)
                row, q, b, h = build(path, ep)
                m = model(path)
                d = mj.MjData(m)
                d.qpos[:] = q
                mj.mj_forward(m, d)
                require(not robot_overlap(m, d), "initial overlap")
                require(
                    row["revision"] == prior["revision"]
                    and sha(row["raw"]) == one["raw_sha"]
                    and np.isfinite(b).all()
                    and np.isfinite(h).all(),
                    "source drift",
                )
                t, vals = signature(m, code, row, path, h)
                one.update(
                    status="eligible",
                    cue=t,
                    body_sha=digest(b),
                    initial_sha=digest(q),
                    hand_sha=digest(h),
                    **score(vals, ref),
                )
        except Exception as exc:
            one.update(reason=str(exc), status="technical", error=traceback.format_exc())
        print(code, ep, one.get("reason", one.get("distance")), flush=True)
    return dict(
        started=stamp,
        ended=now(),
        seed=str(base),
        seed_cue=cue,
        seed_sha=prior["raw_sha"],
        rows=rows,
    )
