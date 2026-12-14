"""Offline teacher-forced SONIC 1.0 diagnostic. No contacts, physics steps or admission decisions."""

from pathlib import Path
import json, sys
from unittest.mock import patch
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.precision import aggregate, wrists, angle_deg
from tools.training import check, frozen
from sonic_transfer.common import (
    BODY,
    NET,
    ENC,
    DEC,
    sha,
    read,
    require,
    norm,
    digest,
    now,
    rot,
    indices,
)
from sonic_transfer.source import model
from sonic_transfer.simulation import Encoder, init, sonic, filtered_print, state


def metrics(m, source, q):
    x, W = wrists(m, source)
    y, R = wrists(m, q)
    return aggregate(
        dict(
            wrist_m=norm(x - y),
            rotation_deg=angle_deg(W, R),
            arm_rad=np.sqrt(np.mean((source[:, -14:] - q[:, -14:]).reshape(-1, 2, 7) ** 2, axis=2)),
        )
    )


@patch.object(sonic, "print", filtered_print, create=True)
def predict(m, initial, b, encoder):
    d, c = init(m, initial)
    require(
        c._policy._session.get_providers()
        == encoder.session.get_providers()
        == ["CPUExecutionProvider"],
        "CPU sessions",
    )
    c.set_env_step_dt(0.02)
    idx = indices(m, BODY)
    ctrl = b[:-1].copy()
    for i, q in enumerate(b[:-1]):
        d.qpos[:7] = q[:7]
        d.qpos[idx] = q[7:]
        if i:
            d.qvel[idx - 1] = (q[7:] - b[i - 1, 7:]) / 0.02
            d.qvel[3:6] = (rot(b[i - 1, 3:7]).inv() * rot(q[3:7])).as_rotvec() / 0.02
        z, _ = encoder.encode(b, i, q[3:7])
        require(c.needs_new_token, "inference clock")
        cmd = c.step(state(d, idx), z)
        ctrl[i, 7:] = cmd.q_target
    require(np.isfinite(ctrl).all() and d.time == 0, "offline prediction")
    return ctrl


def inspect(c, encoder):
    root = c.parents[1]
    pins = frozen(root)
    for f in ("input.npz", "reference.npz", "profile.json", "scene.xml"):
        check(c / f, pins)
    meta = read(c / "profile.json")
    require(
        meta["prefix"] == 65
        and meta["task"] == "faucet"
        and meta["source_token_copy"] == meta["source_token_mix"] == 0,
        "clock",
    )
    with np.load(c / "input.npz") as inp, np.load(c / "reference.npz") as ref:
        b, initial, src = inp["body"], inp["initial"], ref["pose"]
    require(digest(b) == meta["body_sha"] and len(b) == len(src) + 101, "plan")
    m = model(c)
    j = slice(65, 65 + len(src))
    pred = predict(m, initial, b, encoder)
    offline = metrics(m, src, b[j])
    nominal = metrics(m, src, pred[j])
    limits = m.jnt_range[[m.joint(k).id for k in BODY]]
    error = abs(src[:, 7:] - np.clip(src[:, 7:], *limits.T)).max()
    # Only after prediction, read recorded independent outcomes for comparison.
    aud = read(root / "execution_audit.json")
    require(
        aud["passed"] and aud["cases"][c.name] == read(c / "done.json"), "experiment incomplete"
    )
    results = [read(f) for f in sorted(c.glob("try*/result.json"))]
    require(
        len(results) == aud["cases"][c.name]["attempts"]
        and all(
            r["status"] == "complete"
            and r["frames"] == len(pred)
            and r["token_sha"] == results[0]["token_sha"]
            for r in results
        ),
        "coverage",
    )
    measured = [r["faucet_fidelity"]["metrics"] for r in results if "faucet_fidelity" in r]
    return dict(
        experiment=root.name,
        case=c.name,
        source_sha=meta["raw_sha"],
        body_sha=meta["body_sha"],
        source_frames=len(src),
        raw_limit_violation_rad=float(error),
        right_wrist_median_rad=np.median(src[:, -3:], axis=0).tolist(),
        reference=offline,
        nominal_decoder=nominal,
        attempts=len(results),
        physical=sum(a["physical"] for a in results),
        measured_direct=measured[0] if measured else None,
        measured_right_p95_deg=[z["rotation_deg"]["right"]["p95"] for z in measured],
    )


def main(dirs):
    start = now()
    enc = Encoder(NET / ENC)
    data = []
    for p in dirs:
        for c in sorted((p / "cases").iterdir()):
            if not c.is_dir() or read(c / "profile.json")["task"] != "faucet":
                continue
            data.append(inspect(c, enc))
    require(data and len({(r["experiment"], r["case"]) for r in data}) == len(data), "unique cases")
    return dict(
        start=start,
        end=now(),
        physics_steps=0,
        training_decision=False,
        script=sha(__file__),
        models={f: sha(NET / f) for f in [ENC, DEC]},
        providers=["CPUExecutionProvider"],
        scope="50 Hz mode0 reference state history and nominal root orientation, backward differences, policy action history. Forward kinematics of motor targets, not achieved poses. Actual metrics are pre-control samples aligned to source. No training labels changed.",
        rows=data,
    )


if __name__ == "__main__":
    result = main([Path(k).resolve() for k in sys.argv[1:]])
    print("NOMINAL_RESULT=" + json.dumps(result, allow_nan=False))
