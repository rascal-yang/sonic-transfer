"""Dojo H05. Preserve the authored bath counter, basin, door panels and free bottle."""

import numpy as np
import mujoco as mj
from sonic_transfer.common import read, require, rot

SINK = "left_bath_sink"
BOTTLE = "H_soap"
LIMITS = dict(
    up_cos=0.92,
    linear_mps=0.08,
    angular_rps=0.25,
    tail_steps=200,
    load_N=0.05,
    force_normal_z=0.30,
    counter_z=0.845,
    z_tolerance=0.04,
)
COUNTERS = {SINK + "_counter_" + k + "_collision" for k in ("side0", "side1", "end0", "end1")}


def cues(h):
    closed = h[:, [10, 12]].mean(1) > 0.5
    spans = np.flatnonzero(np.diff(np.r_[False, closed, False])).reshape(-1, 2)
    spans = [(int(a), int(b)) for a, b in spans if b - a >= 15]
    require(
        len(spans) == 1 and 5 <= spans[0][0] and spans[0][1] + 16 <= len(h),
        "ambiguous soap grasp or missing release",
    )
    return spans[0]


def configure(m, src, h):
    from adapters import A

    cfg = read(src.parent / "task40_authoring.json")
    obj = cfg["resets"]["H04"][BOTTLE]
    spawn = cfg["robot_spawns"]["H04"]
    a, b = cues(h)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    body = d.body(BOTTLE)
    require(
        np.allclose(body.xpos, obj["position"])
        and np.allclose(body.xquat, obj["quaternion"], atol=1e-6)
        and abs(body.xmat[8]) < 0.15,
        "fallen bottle",
    )
    pairs = [
        {m.geom(i).name for i in c.geom} for c in d.contact if body.id in m.geom_bodyid[c.geom]
    ]
    require(any(p & COUNTERS for p in pairs), "missing initial counter contact")
    root = A / "dojo_src"
    tools = root / "runtime/scene-bundles/full40-render-control/runtime_assets/tools"
    evidence = [
        tools / "g1_scoring_observer.py",
        root / "docs/task-catalog/sources/05_terminal_only_rules.json",
    ]
    return (
        spawn,
        dict(
            initial_contacts=[sorted(p) for p in pairs],
            closure=a,
            release=b,
            side=1,
            grasp_site=d.site("H_soap_grasp").xpos.tolist(),
            prediction="Translate robot XY to align observed right-hand pinch with fixed bottle grasp site. Keep counter and bottle fixed.",
        ),
        evidence,
    )


def project(row, p):
    t = 65 + row["closure"]
    hand = p[t - 4 : t + 10, 1]
    pinch = 0.5 * (hand[:, 3] + hand[:, 1:3].mean(1))
    return np.asarray(row["grasp_site"][:2]) - np.median(pinch[:, :2], axis=0)


def binding(m):
    return (
        m.body(BOTTLE).id,
        m.body("pelvis").id,
        m.geom("reference_apartment_c2_base").id,
        {m.geom(n).id for n in COUNTERS},
        m.joint("H_soap_free").dofadr[0],
    )


def sample(m, d, ids):
    # After mj_step contacts and xpos refer to the pre-integration configuration.
    obj, robot, base, counters, dof = ids
    support = touch = other = 0.0
    force = np.zeros(6)
    for i, c in enumerate(d.contact):
        a, b = c.geom
        sign = 1.0
        if m.geom_bodyid[a] == obj:
            a, b = b, a
            sign = -1.0
        if m.geom_bodyid[b] != obj:
            continue
        mj.mj_contactForce(m, d, i, force)
        fn = max(0.0, force[0])
        if m.body_rootid[m.geom_bodyid[a]] == robot:
            touch += fn
        elif (
            a in counters
            and sign * c.frame[2] >= LIMITS["force_normal_z"]
            and abs(c.pos[2] - LIMITS["counter_z"]) <= LIMITS["z_tolerance"]
        ):
            if b == base:
                support += fn
        else:
            other += fn
    return support, touch, other


def evaluate(m, x, v, samples, sides):
    j = m.joint("H_soap_free")
    i, k = int(j.qposadr[0]), int(j.dofadr[0])
    # Pair each contact solve with its pre-step pose (first substep) and
    # test every corresponding post-tick pose incl. the exported endpoint.
    up = rot(x[:, i + 3 : i + 7]).as_matrix()[:, 2, 2]
    speed = np.linalg.norm(v[:, k : k + 3], axis=1)
    spin = np.linalg.norm(v[:, k + 3 : k + 6], axis=1)
    finger = np.asarray(sides)[:, 2:5].max(1) > 0.1
    metrics = judge(up, speed, spin, np.asarray(samples), finger)
    contact = np.flatnonzero(np.asarray(samples)[:, 1] > LIMITS["load_N"])
    metrics.update(
        last_robot_tick=int(contact[-1] // 4) if len(contact) else -1,
        peak_tick=int(np.argmax(np.asarray(samples)[:, 1]) // 4),
    )
    return dict(
        soap=metrics,
        physical=not metrics["warnings"],
        end=float(up[-1]),
        end_speed=float(speed[-1]),
        first_touch=metrics["first_finger"],
        contact_frames=int(finger.reshape(-1, 4).any(1).sum()),
    )


def judge(up, speed, spin, samples, finger):
    l = LIMITS
    n = len(up) - 1
    require(
        samples.shape == (4 * n, 3)
        and finger.shape == (4 * n,)
        and n >= 51
        and np.isfinite(samples).all()
        and np.isfinite([up, speed, spin]).all(),
        "soap evidence",
    )
    load, touch, other = samples[-l["tail_steps"] :].T
    tail = slice(-l["tail_steps"] // 4 - 1, None)
    f = np.flatnonzero(finger)
    t = int(f[0] // 4) if len(f) else -1
    criteria = dict(
        fallen=abs(up[0]) < 0.15,
        manipulation=65 <= t < n - 50 and up[t] < l["up_cos"],
        upright=up[tail].min() >= l["up_cos"],
        stable=speed[tail].max() <= l["linear_mps"] and spin[tail].max() <= l["angular_rps"],
        base_support=load.min() >= l["load_N"],
        released=touch.max() <= l["load_N"],
        no_other_support=other.max() <= l["load_N"],
    )
    return dict(
        first_finger=t,
        max_up=float(max(up)),
        tail_min_up=float(up[tail].min()),
        tail_speed=float(speed[tail].max()),
        tail_spin=float(spin[tail].max()),
        min_base_N=float(load.min()),
        max_robot_N=float(touch.max()),
        max_other_N=float(other.max()),
        warnings=[k for k, v in criteria.items() if not v],
    )
