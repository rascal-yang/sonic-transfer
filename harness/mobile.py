"""SONIC1 teleop tracking with velocity replanning and local wrist/torso targets."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from route import Route
from sonic_transfer.common import BODY, require, rot, norm, yaw, indices, PLAN, NET, sha, digest

FULL = "mode0 measured quaternion then mode0 velocity planner"
WINDOW = "mode0 measured quaternion, velocity planned legs in declared window, then source pose"


def mode_label(c, n):
    if n <= c["start"]:
        return "mode0 measured quaternion"
    if "stop" in c and n > c["stop"]:
        return WINDOW
    return FULL if c.get("full") else MODE


def scheduled(c, n):
    return range(c["start"], min(n, c.get("stop", n)), c["period"])


MODE = "mode0 measured quaternion then mode1 velocity planner"


def config(gain):
    return dict(
        start=270,
        period=15,
        lookahead=42,
        face_preview=24,
        gain=gain,
        cap=0.65,
        deadzone=0.065,
        seed_start=17,
        filter_sigma=13,
    )


def targets(m, body):
    """FK in the pelvis frame avoids any leakage of object or simulated state."""
    d = mj.MjData(m)
    d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    idx = indices(m, BODY)
    links = [m.body(k).id for k in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")]
    offsets = np.array([[0.18, -0.025, 0], [0.18, 0.025, 0], [0, 0, 0.35]])
    result = []
    for q in body:
        d.qpos[idx] = q[7:]
        mj.mj_kinematics(m, d)
        orient = d.xquat[links].copy()
        pos = d.xpos[links] + rot(orient).apply(offsets)
        result.append(np.r_[pos.ravel(), orient.ravel()])
    out = np.stack(result)
    require(
        np.isfinite(out).all()
        and np.max(norm(np.diff(out[:, :9].reshape(-1, 3, 3), axis=0))) < 0.065,
        "cartesian targets",
    )
    return out


class Mobile:
    def __init__(self, m, b, cfg):
        self.p = Route()
        self.p.qids = indices(m, BODY)
        self.cfg = cfg
        self.local = targets(m, b)
        self.body = b
        self.lo, self.hi = np.array([m.joint(n).range for n in BODY[:12]]).T
        self.legs = b[:, 7:19].copy()
        self.path = gaussian_filter1d(b[:, :2], cfg["filter_sigma"], axis=0)
        if "table_y_limit" in cfg:
            self.path[:, 1] = np.minimum(self.path[:, 1], cfg["table_y_limit"])
        if cfg.get("detour"):
            from clearance import profile

            envelope = profile(
                len(b), [(0, 0), (495, 0), (615, 1), (850, 1), (931, 0), (len(b) - 1, 0)]
            )
            self.path[:, 0] -= envelope * cfg["detour"]
        if "terminal_y" in cfg:
            from clearance import profile

            end = cfg["stop"]
            self.path[:, 1] += cfg["terminal_y"] * profile(
                len(b), [(0, 0), (end - 200, 0), (end - 10, 1), (len(b) - 1, 1)]
            )
        self.face = np.unwrap(yaw(b[:, 3:7]))
        self.calls = []
        self.loaded = [sha(NET / PLAN), self.p.planner.get_providers()]

    def observe(self, i, q):
        p, c = self.p, self.cfg
        p.tick = i
        if (i - c["start"]) % c["period"] == 0:
            goal = self.path[min(i + c["lookahead"], len(self.path) - 1)]
            v = c["gain"] * (goal - q.qpos[:2]) / (0.02 * c["lookahead"])
            speed = norm(v)
            if speed < c["deadzone"]:
                v[:] = 0
            elif speed > c["cap"]:
                v *= c["cap"] / speed
            heading = self.face[min(i + c["face_preview"], len(self.face) - 1)]
            p.plan_legs(q, v, -1.0, facing_yaw=heading)
            require(len(p.ref) >= 37 and np.isfinite(p.ref).all(), "invalid leg plan")
            self.calls.append(
                dict(
                    tick=i,
                    seed=16 + p.serial,
                    mode=1 if norm(v) > 0 else 4,
                    root=q.qpos[:3].copy(),
                    goal=goal,
                    velocity=v,
                    heading=heading,
                    plan_sha=digest(p.ref),
                )
            )
        t = (i - p.ref_tick) * 0.6 + np.arange(10) * 3
        ref = p.sample(t)
        future = p.sample(t + 0.3)
        e = np.zeros(1762, np.float32)
        if c.get("full"):
            from humano.mt.sonic.policy_parameters import mujoco_to_isaaclab as order

            ids = np.minimum(i + np.arange(10) * 5, len(self.body) - 1)
            pose = self.body[ids, 7:].copy()
            speed = (self.body[np.minimum(ids + 1, len(self.body) - 1), 7:] - pose) * 50.0
            pose[:, :12] = ref[:, 7:19]
            speed[:, :12] = (future[:, 7:19] - ref[:, 7:19]) / 0.01
            if c.get("bend"):

                def adjusted(x, dt):
                    scale = np.clip((ids + dt - c["start"]) / 25, 0, 1)
                    w = c["bend"] * scale**2 * (3 - 2 * scale)
                    delta = np.tile([-0.75, 0, 0, 1, -0.25, 0], 2)
                    return np.clip(x + w[:, None] * delta, self.lo, self.hi)

                pose[:, :12] = adjusted(ref[:, 7:19], 0)
                speed[:, :12] = (adjusted(future[:, 7:19], 0.5) - pose[:, :12]) / 0.01
            if "pose_ratio" in c:
                ratio = c["pose_ratio"]
                require(0 < ratio < 1, "near-source pose coefficient")
                angles = self.legs[ids]
                rate = (self.legs[np.minimum(ids + 1, len(self.legs) - 1)] - angles) * 50.0
                pose[:, :12] = (1 - ratio) * pose[:, :12] + ratio * angles
                speed[:, :12] = (1 - ratio) * speed[:, :12] + ratio * rate
            e[4:294] = pose[:, order].ravel()
            e[294:584] = speed[:, order].ravel()
            e[601:661] = (rot(q.qpos[3:7]).inv() * rot(ref[:, 3:7])).as_matrix()[:, :, :2].ravel()
            return e
        e[0] = 1
        e[595:601] = (rot(q.qpos[3:7]).inv() * rot(ref[0, 3:7])).as_matrix()[:, :2].ravel()
        e[661:781] = ref[:, 7:19].ravel()
        e[781:901] = ((future[:, 7:19] - ref[:, 7:19]) / 0.01).ravel()
        if c.get("source_leg_ratio"):
            w = c["source_leg_ratio"]
            ids = np.minimum(i + np.arange(10) * 5, len(self.legs) - 1)
            source = self.legs[ids]
            speed = (self.legs[np.minimum(ids + 1, len(self.legs) - 1)] - source) * 50.0
            e[661:781] = (1 - w) * e[661:781] + w * source.ravel()
            e[781:901] = (1 - w) * e[781:901] + w * speed.ravel()
        e[901:922] = self.local[i]
        return e

    def encode(self, i, q, enc):
        e = self.observe(i, q)
        z = enc.session.run(None, {enc.session.get_inputs()[0].name: e[None]})[0][0]
        require(z.shape == (64,) and np.isfinite(z).all(), "teleop latent")
        return z.copy(), e
