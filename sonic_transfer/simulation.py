"""Single-process SONIC 1.0 runner. CPU session settings are local to controller creation."""

import collections
import hashlib
import time
from unittest.mock import patch

import mujoco as mj
import numpy as np
import onnxruntime as ort
from humano.mt.base import RobotState
from humano.mt.sonic import controller as sonic

from .common import (
    BODY,
    CONFIG,
    DEC,
    ENC,
    HAND,
    NET,
    digest,
    indices,
    norm,
    now,
    nth,
    require,
    rot,
    sha,
)
from .encoding import ENCODER_SHA, Encoder
from .source import geometry

DECODER_SHA = "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed"


def robot_overlap(m, d):
    return any(
        m.body_rootid[m.geom_bodyid[k]] == m.body("pelvis").id
        for con in d.contact
        for k in con.geom
    )


def state(d, b):
    return RobotState(
        d.qpos[b].copy(),
        d.qvel[b - 1].copy(),
        d.qpos[3:7].copy(),
        d.qvel[3:6].copy(),
        float(d.qpos[2]),
    )


def init(m, q):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    require(not robot_overlap(m, d), "Robot overlap at reset")
    require(sha(NET / DEC) == DECODER_SHA, "Unexpected decoder")
    native_session = ort.InferenceSession

    def single_thread(path, sess_options=None, **kw):
        opt = sess_options or ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        return native_session(path, opt, **kw)

    with patch.object(ort, "InferenceSession", single_thread):
        c = sonic.SonicController(NET / DEC, CONFIG, provider="cpu")
    c.reset(reload_model=False)
    c.set_env_step_dt(0.005)
    c.prime_history_from_state(state(d, indices(m, BODY)))
    return d, c


def filtered_print(*args, **kw):
    if not args or not str(args[0]).startswith("[SONIC][DEBUG]"):
        print(*args, **kw)


def gids(m, names):
    return np.array(
        [
            next(
                k
                for k in range(m.ngeom)
                if m.body(m.geom_bodyid[k]).name == n and m.geom_contype[k]
            )
            for n in names
        ]
    )


@patch.object(sonic, "print", filtered_print, create=True)
def simulate(m, q, h, body=None, tape=None):
    require((body is None) != (tape is None), "Choose exactly one control interface")
    require(
        len(h) > 0 and h.shape == (len(h), 14) and np.isfinite(h).all(), "Invalid finger targets"
    )
    require(
        body.shape == (len(h) + 1, 36)
        if tape is None
        else tape.shape == (len(h), 64) and np.isfinite(tape).all(),
        "Invalid control shape",
    )
    t = time.monotonic()
    start = now()
    d, c = init(m, q)
    require(all(np.isfinite(q)), "Invalid initial qpos")
    enc = Encoder(NET / ENC) if tape is None else None
    loaded = {DEC: dict(providers=c._policy._session.get_providers(), sha=DECODER_SHA)}
    if enc:
        loaded[ENC] = dict(providers=enc.session.get_providers(), sha=ENCODER_SHA)
    require(
        all(v["providers"] == ["CPUExecutionProvider"] for v in loaded.values()),
        "Wrong inference provider",
    )
    b = indices(m, BODY)
    hi = indices(m, HAND)
    ba, ha = [np.array([m.actuator(k).id for k in keys]) for keys in (BODY, HAND)]
    names = [m.body(i).name for i in m.geom_bodyid]
    rob = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    fingers = gids(m, ["right_hand_" + k + "_link" for k in ["thumb_2", "index_1", "middle_1"]])
    spec = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(m, spec))
    integr = hashlib.sha256()
    motor = hashlib.sha256()

    def snap():
        mj.mj_getState(m, d, buf, spec)
        integr.update(buf.tobytes())
        motor.update(d.ctrl.tobytes())

    snap()
    steps = 0
    trace = []
    tok = []
    forces = []
    events = collections.Counter()
    vel = np.zeros(6)
    force = np.zeros(6)
    extra = []
    slip = []
    status = "complete"
    wr = m.body("left_wrist_yaw_link").id
    for i, hand in enumerate(h):
        z = enc.encode(body, i, d.qpos[3:7].copy())[0] if enc else tape[i]
        for a in range(4):
            assert c.needs_new_token == (a == 0)
            cmd = c.step(state(d, b), z)
            if a == 0:
                tok.append(c._token_data.copy())
                assert np.array_equal(tok[-1], z)
            d.ctrl[ba] = (
                cmd.kp * (cmd.q_target - d.qpos[b])
                + cmd.kd * (cmd.dq_target - d.qvel[b - 1])
                + cmd.tau_ff
            )
            d.ctrl[ha] = 1.5 * (hand - d.qpos[hi]) - 0.1 * d.qvel[hi - 1]
            mj.mj_step(m, d)
            steps += 1
            snap()
            assert np.isfinite(buf).all() and not d.warning.number.any()
            f = np.zeros(11)
            side = np.zeros(3)
            for ii, con in enumerate(d.contact):
                x, y = con.geom
                if not rob[x] and not rob[y] and "target" not in [names[x], names[y]]:
                    continue
                if rob[y] or (not rob[x] and names[y] == "target"):
                    x, y = y, x
                u = names[x]
                v = "floor" if y == m.geom("floor").id else names[y]
                mj.mj_contactForce(m, d, ii, force)
                fn = float(force[0])
                if u == "target" and v == "table2":
                    f[10] = 1
                if fn <= 0.1:
                    continue
                if "ankle_roll" in u and v == "floor":
                    if fn > 12:
                        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, x, vel, 0)
                        slip.append(float(norm(vel[3:5])))
                    continue
                events[u + "@" + v] += 1
                if u == "target":
                    j = {"table": 3, "table2": 4, "floor": 5}.get(v, 6)
                elif rob[y]:
                    if "_hand_" in u and "_hand_" in v and u[:4] == v[:4]:
                        j = 9
                    else:
                        j = 8
                elif (
                    v == "target" and u.startswith("right_") and ("_hand_" in u or "wrist_yaw" in u)
                ):
                    j = 0 if "thumb" in u else 1 if ("index" in u or "middle" in u) else 2
                elif v == "floor":
                    j = 7
                else:
                    j = 6
                f[j] += fn
                if j == 6:
                    side[
                        0
                        if v == "target" and u.startswith("left_")
                        else 1
                        if u.startswith("right_hand") and v == "table"
                        else 2
                    ] += fn
            forces.append(f)
            extra.append(side)
            if d.qpos[2] < 0.415 or rot(d.qpos[3:7]).as_matrix()[2, 2] < 0.5 or f[7] > 1:
                status = "fall_or_floor"
                break
        mj.mj_kinematics(m, d)
        center = np.stack(
            [
                d.xpos[m.geom_bodyid[g]] + d.xmat[m.geom_bodyid[g]].reshape(3, 3) @ m.geom_pos[g]
                for g in fingers
            ]
        )
        trace.append(
            (d.qpos.copy(), geometry(m, d), d.xpos[wr].copy(), center, d.qvel[49:55].copy())
        )
        if status != "complete":
            break
    x, w, left, tips, objvel = map(np.stack, zip(*trace))
    tokens = np.stack(tok)
    ff = np.array(forces)
    assert len(tokens) == c._control_tick_count
    a = dict(
        started_at=start,
        ended_at=now(),
        simulation_wall_s=time.monotonic() - t,
        sim_s=d.time,
        steps=steps,
        status=status,
        frames=len(tokens),
        expected=len(h),
        events=events,
        loaded=loaded.copy(),
        mode="actual quaternion mode0" if enc else "fresh tape decoder",
        initial_sha=digest(q),
        token_sha=digest(tokens),
        hand_sha=digest(h[: len(tokens)]),
        integration_sha=integr.hexdigest(),
        motor_sha=motor.hexdigest(),
        trace_sha=digest(x),
        force_sha=digest(ff),
        foot_slip_p95=nth(slip) if slip else 99.0,
        loaded_sole_samples=len(slip),
    )
    a["other_force_sha"] = digest(np.array(extra))
    a["other_peak"] = np.array(extra).max(0)
    a["other_last_step"] = [
        int(np.where(z > 0)[0][-1]) + 1 if z.any() else 0 for z in np.array(extra).T
    ]
    return a, dict(
        other=np.array(extra),
        qpos=x,
        wrist=w,
        left=left,
        tips=tips,
        vel=objvel,
        forces=ff,
        tokens=tokens,
    )


def tracking(m, data, body, r):
    from .common import PRE, stats

    length = min(len(r["tokens"]) - PRE, len(data["source"]))
    if length <= 0:
        return {"coverage": 0}
    ix = slice(PRE, PRE + length)
    w = r["wrist"][ix]
    src = data["wrists"][:length]
    x = r["qpos"][ix]
    return dict(
        coverage=length / len(data["source"]),
        wrist_m=stats(norm(w[:, :3] - src[:, :3])),
        wrist_rad=stats((rot(w[:, 3:7]).inv() * rot(src[:, 3:7])).magnitude()),
        root_xy_m=stats(norm(x[:, :2] - data["source"][:length, :2])),
        body_rad=stats(np.mean((x[:, indices(m, BODY)] - body[ix, 7:]) ** 2, 1) ** 0.5),
    )
