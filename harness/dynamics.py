"""Replay generator and audit of load, sustained completion, motion and exactness."""

import hashlib
import time
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from humano.datasets.sonic_replay_export import task_start_snapshot
from gates import interaction
from contact_review import summarize
from sources import HINGE, LID

from sonic_transfer.common import (
    BODY,
    DEC,
    ENC,
    HAND,
    NET,
    digest,
    indices,
    norm,
    now,
    nth,
    read,
    require,
    rot,
    stats,
)
from sonic_transfer.quality import LIMITS, smooth_quality
from sonic_transfer.simulation import (
    DECODER_SHA,
    ENCODER_SHA,
    Encoder,
    filtered_print,
    init,
    sonic,
    state,
)


def distance(m, d, rig, fix):
    a = d.geom_xpos[rig, None, :] - d.geom_xpos[None, fix, :]
    lb = np.linalg.norm(a, axis=2) - m.geom_rbound[rig, None] - m.geom_rbound[None, fix]
    best = 10.0
    for k in np.argsort(lb, axis=None):
        i, j = divmod(int(k), len(fix))
        if lb[i, j] > best:
            break
        best = min(best, mj.mj_geomDistance(m, d, rig[i], fix[j], best, None))
    return best


def evaluate(m, row, a, x, force, dist, sides):
    task = row["task"]
    ix = lambda name: m.joint(name).qposadr[0]
    post = x[:, :]
    speed = float(norm(post[-1, :2] - post[-15, :2]) / 0.28)
    touch = force[:, 0].reshape(-1, 4).max(1) > 0.1
    a.update(
        end_speed=speed,
        contact_frames=int(touch.sum()),
        first_touch=int(touch.argmax()) if touch.any() else -1,
    )
    if task == "redcan":
        from openhlm import evaluate as assess_transfer

        return assess_transfer(m, row, a, x, sides)
    if "target" in row:
        return interaction(m, row, a, x, force, sides)
    if task == "can":
        # Identical full integration and motor commands required against the original independent certificate.
        old = read(Path(row["parent"]) / "replay.json")
        require(
            old["certified"] and old["accepted"] and old["physical"] and old["quality"],
            "invalid parent",
        )
        a.update(end_lift=float(post[-1, 52] - post[0, 52]), settle=old["settle"])
        return True
    if task == "walk":
        a.update(distance_start=dist[0], distance_max_tail=max(dist[1:]), distance_end=dist[-1])
        return bool(dist[0] >= 3 and max(dist[1:]) <= 0.35 and speed <= 0.25)
    if task == "body":
        return False
    if task in ("lid", "cycle"):
        frac = -post[:, ix(HINGE)] / 1.51844
        a.update(min_fraction=float(frac.min()), end_fraction=float(frac[-1]))
        ok = min(frac[-15:]) >= 0.80 and speed <= 0.25 and touch.sum() >= 2 and touch.argmax() >= 65
        if task == "cycle":
            close = np.where(np.convolve((frac <= 0.20).astype(int), np.ones(5), "valid") >= 5)[0]
            a["closed_at"] = int(close[0]) if len(close) else -1
            ok = (
                ok
                and len(close) > 0
                and touch[: close[0] + 5].any()
                and touch[close[0] + 5 :].any()
            )
        return bool(ok)
    if task == "office_chair":
        idx = ix("articulate_floating_base")
        v = post[:, idx] - post[0, idx]
        ok = v > 0.80
    elif task == "door":
        v = post[:, ix("articulate_joint_1")]
        ok = v < -0.16
    elif task == "oven":
        v = np.maximum(*[post[:, ix("articulate_joint_" + i)] for i in ("1", "2")])
        ok = v > 1.4
    else:
        v = post[:, ix("articulate_joint_0")]
        ok = abs(v) > 0.7 if task == "faucet" else v > 0.8
    a.update(
        start=float(v[0]),
        end=float(v[-1]),
        minimum=float(v.min()),
        maximum=float(v.max()),
        native_end=bool(ok[-1]),
        native_frames=int(ok.sum()),
    )
    return bool(
        ok[-15:].all()
        and not ok[0]
        and touch.sum() >= 2
        and 65 <= touch.argmax() <= ok.argmax()
        and speed <= 0.25
    )


@patch.object(sonic, "print", filtered_print, create=True)
def simulate(m, row, q, h, body, tape=None):
    start = now()
    t = time.monotonic()
    d, c = init(m, q)
    snapshot = task_start_snapshot(d, c)
    enc = Encoder(NET / ENC) if tape is None else None
    task = row["task"]
    b = indices(m, BODY)
    hi = indices(m, HAND)
    ba, ha = [np.array([m.actuator(k).id for k in keys]) for keys in (BODY, HAND)]
    loaded = {DEC: [DECODER_SHA, c._policy._session.get_providers()]}
    if enc:
        loaded[ENC] = [ENCODER_SHA, enc.session.get_providers()]
    require(all(v[1] == ["CPUExecutionProvider"] for v in loaded.values()), "provider")
    require(
        body.shape == (len(h) + 1, 36) and h.shape == (len(h), 14) and np.isfinite(h).all(), "shape"
    )
    names = [m.body(i).name for i in m.geom_bodyid]
    rob = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    mobile = None
    if enc and "mobile" in row:
        from mobile import Mobile, mode_label, PLAN

        mobile = Mobile(m, body, row["mobile"])
        require(digest(mobile.local) == row["local_sha"], "teleop targets changed")
        loaded[PLAN] = mobile.loaded
    if task == "walk":
        rig = np.where(rob & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))[0]
        fix = np.array([i for i, n in enumerate(names) if n.startswith("crapper_")])
        dist = [distance(m, d, rig, fix)]
    else:
        dist = []
    fl = m.geom("floor").id
    obj = set()
    sides = []
    if "target" in row:
        obj.add(row["target"])
    elif task in ("lid", "cycle"):
        obj.add(LID)
    elif task == "can":
        obj.add("target")
    elif task not in ("walk", "body"):
        for k in range(m.nbody):
            j = k
            while j > 0:
                if j == m.body("articulate_base").id:
                    obj.add(m.body(k).name)
                    break
                j = m.body_parentid[j]
    wr = np.array([m.body(k + "_wrist_yaw_link").id for k in ("left", "right")])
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
    slip = []
    handle_geoms = (
        {m.geom(k).id for k in ("factory_c269", "I06_handle_base_contact")}
        if task == "warehouse"
        else {m.geom("link_0_collision").id}
        if task == "faucet"
        else set()
    )
    if task == "basket":
        from retail import BAR, HANDLE

        handle_bar = m.geom(BAR).id
        basket_parts = {HANDLE, "R08"}
    if task == "soap":
        import soap

        soap_ids = soap.binding(m)
        soap_samples = []
    impacts = {}
    phase_peaks = {}
    boundaries = (200, 450, 567, 620, 740, 1050, 1250, 1456, len(h) + 1)
    if row.get("lane") == "trash" and "events" in row:
        e = row["events"]
        boundaries = sorted(
            {
                e["opening"] + 60,
                e["anchor"] - 111,
                e["close"],
                e["close"] + 53,
                e["start"],
                (e["start"] + e["stop"]) // 2,
                e["stop"],
                e["release"],
                len(h) + 1,
            }
        )
    environmental = {}
    forces = []
    can_samples = []
    vel = np.zeros(6)
    force = np.zeros(6)
    stop = "complete"
    states = [d.qpos.copy()]
    vels = [d.qvel.copy()]
    times = [d.time]
    wrist = []
    log = []
    observations = []
    original = None
    for i, hand in enumerate(h):
        if enc:
            if mobile and mobile.cfg["start"] <= i < mobile.cfg.get("stop", len(h)):
                z, obs = mobile.encode(i, d, enc)
            else:
                z, obs = enc.encode(body, i, d.qpos[3:7].copy())
            observations.append(obs)
        else:
            z = tape[i]
        for sub in range(4):
            require(c.needs_new_token == (sub == 0), "control tick")
            cmd = c.step(state(d, b), z)
            if not sub:
                log.append(c.last_tick_trace.copy())
                require(np.array_equal(log[-1]["token_state"], z), "latent changed")
            d.ctrl[ba] = (
                cmd.kp * (cmd.q_target - d.qpos[b])
                + cmd.kd * (cmd.dq_target - d.qvel[b - 1])
                + cmd.tau_ff
            )
            d.ctrl[ha] = 1.5 * (hand - d.qpos[hi]) - 0.1 * d.qvel[hi - 1]
            mj.mj_step(m, d)
            steps += 1
            snap()
            require(np.isfinite(buf).all() and not d.warning.number.any(), "numerical error")
            if row.get("lane") == "mp_can":
                from mp_can import measure

                can_samples.append(measure(m, d, names, rob, fl))
            if task == "soap":
                soap_samples.append(soap.sample(m, d, soap_ids))
            f = np.zeros(5)
            side = np.zeros(6)
            pairs = {}
            for ii, con in enumerate(d.contact):
                x, y = con.geom
                if not (rob[x] or rob[y]):
                    if task == "redcan" and {names[x], names[y]} == {"payload", "orange_pad"}:
                        mj.mj_contactForce(m, d, ii, force)
                        side[5] += max(float(force[0]), 0)
                    if task == "basket" and (
                        (names[x] in basket_parts) != (names[y] in basket_parts)
                    ):
                        mj.mj_contactForce(m, d, ii, force)
                        side[5] += max(float(force[0]), 0)
                    if task == "marker" and (names[x] in obj or names[y] in obj):
                        mj.mj_contactForce(m, d, ii, force)
                        side[5] += max(float(force[0]), 0)
                    continue
                if not rob[x]:
                    x, y = y, x
                u, v = names[x], names[y]
                mj.mj_contactForce(m, d, ii, force)
                fn = float(force[0])
                if fn <= 0.1:
                    continue
                if y == fl and "ankle_roll" in u:
                    if fn > 12:
                        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, x, vel, 0)
                        slip.append(float(norm(vel[3:5])))
                    continue
                if rob[y]:
                    key = 4 if "_hand_" in u and "_hand_" in v and u[:4] == v[:4] else 3
                    f[key] += fn
                    pairs.setdefault(key, []).append([u, v, fn])
                elif y == fl:
                    f[2] += fn
                elif v in obj and ("_hand_" in u or "wrist_yaw" in u):
                    if y in handle_geoms and "_hand_" in u:
                        side[2] += fn
                    f[0] += fn
                    side[int(u.startswith("right"))] += fn
                    if row.get("side") == int(u.startswith("right")) and (
                        task != "basket" or y == handle_bar
                    ):
                        for digit, part in enumerate(("thumb", "index", "middle")):
                            if "_hand_" + part + "_" in u:
                                side[digit + 2] += fn
                else:
                    f[1] += fn
                    pairs.setdefault(1, []).append([u, v, fn])
                    if row.get("lane") in ("hiw_stereo", "trash", "openhlm") or row.get(
                        "cycle_fine"
                    ):
                        contact = environmental.setdefault(
                            u + "/" + v, dict(first=i, last=i, peak_N=0.0, peak_tick=i)
                        )
                        contact["last"] = i
                        if fn > contact["peak_N"]:
                            contact.update(peak_N=fn, peak_tick=i)
            for j, details in pairs.items():
                label = {1: "external", 3: "self", 4: "same_hand"}[j]
                if f[j] > impacts.get(label, {}).get("N", 0):
                    impacts[label] = dict(tick=i, substep=sub, N=f[j], pairs=details)
            if row.get("lane") == "trash":
                phase = next(tick for tick in boundaries if i < tick)
                group = phase_peaks.setdefault("until_" + str(phase), {})
                for j, label in ((0, "grip"), (1, "external"), (3, "self")):
                    if f[j] > group.get(label, {}).get("N", 0):
                        group[label] = dict(tick=i, substep=sub, N=f[j], pairs=pairs.get(j, []))
            sides.append(side)
            forces.append(f)
            if (
                d.qpos[2] < (0.415 if task == "can" else 0.47)
                or rot(d.qpos[3:7]).as_matrix()[2, 2] < 0.5
                or f[2] > 0.1
            ):
                stop = "fall_or_floor"
                break
        mj.mj_kinematics(m, d)
        states.append(d.qpos.copy())
        vels.append(d.qvel.copy())
        times.append(d.time)
        wrist.append(d.xpos[wr].copy())
        if stop != "complete":
            break
        if i + 1 == row.get("original_ticks"):
            original = dict(
                steps=steps,
                motor_sha=motor.hexdigest(),
                integration_sha=integr.hexdigest(),
                trace_sha=digest(np.asarray(states)),
                hand_sha=digest(h[: i + 1]),
            )
        if task in ("walk", "lid", "cycle") and i >= len(h) - 15:
            mj.mj_fwdPosition(m, d)
            if task == "walk":
                dist.append(distance(m, d, rig, fix))
    n = len(log)
    z = {k: np.stack([x[k] for x in log]).astype(float) for k in log[0]}
    z["encoder_obs"] = np.asarray(observations, float) if enc else np.zeros((n, 1762))
    z["encoder_obs_valid"] = np.full(n, bool(enc))
    x = np.array(states)
    f = np.stack(forces)
    v = np.stack(vels)
    a = dict(
        peak_impacts=impacts,
        phase_peaks=phase_peaks,
        environmental=environmental,
        started_at=start,
        ended_at=now(),
        simulation_wall_s=time.monotonic() - t,
        steps=steps,
        sim_s=d.time,
        frames=n,
        status=stop,
        expected=len(h),
        mode="mode0 measured quaternion" if enc else "exact decoder replay",
        loaded=loaded,
        initial_sha=digest(q),
        motor_sha=motor.hexdigest(),
        integration_sha=integr.hexdigest(),
        token_sha=digest(z["token_state"]),
        hand_sha=digest(h[:n]),
        force_sha=digest(f),
        trace_sha=digest(x),
        velocity_sha=digest(v),
        wbc_sha=digest(z["decoder_target_action"]),
        physical=False,
        quality=False,
        accepted=False,
    )
    if original:
        original.update(token_sha=digest(z["token_state"][: row["original_ticks"]]))
        a.update(original_horizon=original)
    if mobile:
        require(
            np.array_equal(
                z["encoder_obs"][:, 0],
                (np.arange(n) >= mobile.cfg["start"]) & (not mobile.cfg.get("full")),
            ),
            "mode mismatch",
        )
        a.update(
            mode=mode_label(mobile.cfg, n),
            planner_window=[mobile.cfg["start"], min(n, mobile.cfg.get("stop", n))],
            planner_calls=mobile.calls,
            mode0_ticks=int((z["encoder_obs"][:, 0] == 0).sum()),
            mode1_ticks=int((z["encoder_obs"][:, 0] == 1).sum()),
            local_sha=digest(mobile.local),
        )
    if stop == "complete":
        require(steps == 4 * len(h), "step count")
        if "parent" in row:
            old = read(Path(row["parent"]) / "replay.json")
            a["parent_match"] = {
                k: old[k] == a[k]
                for k in [
                    "token_sha",
                    "hand_sha",
                    "initial_sha",
                    "motor_sha",
                    "integration_sha",
                    "steps",
                ]
            }
            require(all(a["parent_match"].values()), str(a["parent_match"]))
        if task == "soap":
            a.update(soap.evaluate(m, x, v, soap_samples, sides))
        elif task == "basket":
            from retail import evaluate as evaluate_basket

            a.update(evaluate_basket(m, row, x[1:], v[1:], sides))
            from retail import force_timing

            a["basket"]["load"] = force_timing(f, row["closure"] + 65)
        elif task == "warehouse":
            from warehouse import evaluate as warehouse_review

            w = warehouse_review(m, x[1:], v[1:], np.asarray(sides)[:, 2:3])
            a.update(
                warehouse=w,
                physical=not w["warnings"],
                end=w["angle_end"],
                end_speed=w["tail_speed_peak"],
                first_touch=w["handle_first"],
                contact_frames=w["handle_ticks"],
            )
        elif row.get("lane") == "mp_can":
            a["physical"] = False  # assessed on the full can-specific force channels below
        else:
            a["physical"] = evaluate(m, row, a, x[1:], f, dist, sides)
        if task == "faucet":
            from simple_turn import quality as turn_quality, JOINT

            hinge = m.joint(JOINT)
            a["lever"] = turn_quality(
                x[1:, hinge.qposadr[0]],
                v[1:, hinge.dofadr[0]],
                np.asarray(sides)[:, 2].reshape(-1, 4).max(1) > 0.1,
            )
            a["physical"] = a["physical"] and a["lever"]["passed"]
        if row.get("cycle_fine") or row.get("hinge_profile"):
            from lid_cycle import review as cycle_audit

            a["cycle_review"] = cycle_audit(m, x[1:], f, a)
        if task in ("carton", "marker"):
            from dojo_lift import evidence

            a["lift_review"] = evidence(row, sides, x, m, f)
        if row.get("lane") == "trash":
            from bag import review

            a["grip_review"] = review(m, row, x, h, sides)
            a["grip_peak_tick"] = int(np.argmax(f[:, 0]) // 4)
            a["grip_review"]["last_opposed"] = (
                int(
                    np.flatnonzero(
                        ((np.asarray(sides)[:, 2] > 0.1) & (np.asarray(sides)[:, 3:5] > 0.1).any(1))
                    )[-1]
                    // 4
                )
                if a["opposed_frames"]
                else None
            )
        if row.get("lane") == "hiw_stereo":
            from hiw_intake import review

            a["grip_review"] = review(m, row, x, h, sides)
        if task == "bottle":
            a["grip_review"] = summarize(m, row, x, h, sides, f)
        metrics = smooth_quality(x[1:, b], np.array(wrist))
        metrics.update(
            foot_slip_p95=nth(slip) if slip else 99.0,
            grip_peak=f[:, 0].max(),
            external_peak=f[:, 1].max(),
            self_peak=f[:, 3].max(),
            self_finger_peak=f[:, 4].max(),
        )
        a["metrics"] = metrics
        a["flags"] = [k for k in metrics if metrics[k] > LIMITS[k]]
        a["quality"] = not a["flags"]
        a["accepted"] = a["quality"] and a["physical"]
        if row.get("lane") == "mp_can":
            from mp_can import assess

            assess(m, a, x, v, wrist, can_samples)
        a["tracking"] = dict(
            body_rad=stats(np.mean((x[1:, b] - body[:-1, 7:]) ** 2, axis=1) ** 0.5),
            root_xy_m=stats(norm(x[1:, :2] - body[:-1, :2])),
            root_rad=stats((rot(x[1:, 3:7]).inv() * rot(body[:-1, 3:7])).magnitude()),
        )
    return a, dict(qpos=x, qvel=v, times=np.array(times), **z), snapshot
