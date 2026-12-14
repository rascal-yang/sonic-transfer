"""1317 physical and motion gates for a 3-second hold, evaluated separately."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

from .common import BODY, PRE, TAIL, indices, norm, nth, require, rot


def longest(mask):
    return max(
        [b - a for a, b in np.diff(np.r_[0, mask, 0].astype(int)).nonzero()[0].reshape(-1, 2)] + [0]
    )


def smooth_quality(q, w):
    speed = norm(np.diff(w, axis=0)) * 50
    acc = norm(np.diff(gf(w, 1.5, axis=0), n=2, axis=0)) * 2500
    return dict(
        wrist_speed_peak=float(speed.max()),
        wrist_accel_p95=nth(acc),
        body_speed_p95=nth(abs(np.diff(q, axis=0) * 50).max(1)),
        body_speed_peak=float(abs(np.diff(q, axis=0) * 50).max()),
    )


LIMITS = dict(
    wrist_speed_peak=2.5,
    wrist_accel_p95=20.0,
    body_speed_p95=5.0,
    body_speed_peak=12.0,
    foot_slip_p95=0.18,
    grip_peak=50.0,
    external_peak=10.0,
    self_peak=30.0,
    self_finger_peak=30.0,
)


def assess(m, a, r):
    f = r["forces"]
    x = r["qpos"]
    n = len(x)
    if a["status"] != "complete":
        a.update(physical=False, quality=False, accepted=False, reason=a["status"])
        return
    require(
        a["steps"] == 4 * n
        and n == a["expected"]
        and n > PRE + TAIL
        and f.shape == (4 * n, 11)
        and r["other"].shape == (4 * n, 3),
        "Truncated trace",
    )
    require(
        all(r[k].shape == (n, d) for k, d in [("left", 3), ("vel", 6), ("wrist", 10)])
        and x.shape == (n, m.nq),
        "Bad state layout",
    )
    for key in ("wrist", "left", "vel", "qpos", "other", "forces"):
        require(np.isfinite(r[key]).all(), "Nonfinite " + key)
    require(np.isfinite(a["foot_slip_p95"]), "Missing slip measurement")
    a["other_peak"] = r["other"].max(0)
    f4 = f.reshape(n, 4, -1)
    fm = f4.max(1)
    dz = x[:, 52] - x[0, 52]
    obj = x[:, 50:53]
    hand = fm[:, :3].sum(1) > 0.2
    opp = (fm[:, 0] > 0.2) & (fm[:, 1] > 0.2)
    lift = (dz >= 0.02) & (fm[:, 3:6].sum(1) < 0.1) & hand
    stable = longest(lift)
    end = n - TAIL
    native = dz >= 0.018

    def native_ok(k):
        return bool(native[k - 1])

    carried = float(norm(obj[lift, :2] - obj[0, :2]).max()) if lift.any() else 0.0
    physical = bool(
        native_ok(end)
        and lift[-20:].all()
        and stable >= 20
        and opp[-25:].sum() >= 12
        and not fm[:, 5].any()
    )
    b = indices(m, BODY)
    metrics = smooth_quality(x[:, b], np.stack([r["wrist"][:, :3], r["left"]], 1))
    metrics.update(
        foot_slip_p95=a["foot_slip_p95"],
        grip_peak=float(f[:, :3].sum(1).max()),
        external_peak=float(f[:, 6].max()),
        self_peak=float(f[:, 8].max()),
        self_finger_peak=float(f[:, 9].max()),
    )
    flags = [k for k, v in metrics.items() if v > LIMITS[k]]
    a.update(
        native_endpoint=native_ok(end),
        native_tail=native_ok(n),
        lift_max=float(dz.max()),
        end_lift=float(dz[-1]),
        opposing_lift_frames=int((opp & lift).sum()),
        held=stable,
        carry_m=carried,
        hand_frames=int(hand.sum()),
        support_tail=int((fm[-25:, 4] > 0.1).sum()),
        physical=physical,
        quality=not flags,
        flags=flags,
        metrics=metrics,
        accepted=physical and not flags,
        reason="pass"
        if physical and not flags
        else "motion quality"
        if physical
        else "grasp or sustained lift"
        if stable < 20
        else "endpoint or settling",
    )
    rr = r["wrist"]
    rel = rot(rr[:, 3:7]).inv().apply(x[:, 50:53] - rr[:, :3])
    slip = float(norm(rel[-51:] - rel[-51]).max())
    settle = dict(
        slip_last_s_m=slip,
        peak_linear_last_300ms=float(norm(r["vel"][-15:, :3]).max()),
        peak_angular_last_300ms=float(norm(r["vel"][-15:, 3:]).max()),
        opposition_last_1s=int(opp[-50:].sum()),
        min_final_2s_m=float(dz[-100:].min()),
    )
    stable = bool(
        lift[-100:].all()
        and settle["opposition_last_1s"] >= 40
        and slip <= 0.0075
        and settle["peak_linear_last_300ms"] <= 0.04
        and settle["peak_angular_last_300ms"] <= 0.5
    )
    a["settle"] = settle
    a["short_rule"] = a["physical"]
    a["physical"] = physical and stable
    a["accepted"] = a["physical"] and a["quality"]
    if not stable:
        a["reason"] = "hold stability"

    if a["other_peak"][0] > 0.1:
        a["quality"] = a["accepted"] = False
        a["flags"].append("left_target")
        a["reason"] = "left_target"
