"""Plan a nominal leg trajectory from the demonstrated odometry, with no simulator integration."""

import importlib.util
from pathlib import Path
import numpy as np
import onnxruntime as ort
from types import SimpleNamespace
from sonic_transfer.common import ROOT, NET, PLAN, sha, require, yaw, norm, digest
from scipy.ndimage import gaussian_filter1d
from clearance import profile

NATIVE = ROOT / "cap-sim/src/cap_sim/backends/native_sonic.py"
spec = importlib.util.spec_from_file_location("_native_route", NATIVE)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class Route:
    plan_legs = native.Sonic.plan_legs
    sample = native.Sonic.sample

    def __init__(self):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.planner = ort.InferenceSession(
            str(NET / PLAN), sess_options=opt, providers=["CPUExecutionProvider"]
        )
        require(self.planner.get_providers() == ["CPUExecutionProvider"], "planner provider")
        self.qids = np.arange(7, 36)
        self.ref = None
        self.serial = self.ref_tick = self.tick = 0


def plan(body, gain):
    path = gaussian_filter1d(body[:, :2], sigma=13, axis=0)
    face = np.unwrap(yaw(body[:, 3:7]))
    start, stop = 270, len(body) - 1
    n = Route()
    generated = body.copy()
    logs = []
    for i in range(start, stop, 15):
        n.tick = i
        prev = body[i].copy() if n.ref is None else n.sample(np.array([(i - n.ref_tick) * 0.6]))[0]
        goal = min(i + 42, stop)
        v = gain * (path[goal] - prev[:2]) / 0.84
        if norm(v) < 0.075:
            v[:] = 0
        if norm(v) > 0.6:
            v *= 0.6 / norm(v)
        heading = face[min(i + 24, stop)]
        n.plan_legs(SimpleNamespace(qpos=prev), v, -1.0, facing_yaw=heading)
        require(len(n.ref) > 12 and np.isfinite(n.ref).all(), "planner invalid")
        j = min(i + 15, stop + 1)
        generated[i:j] = n.sample(0.6 * np.arange(j - i))
        logs.append(
            dict(
                tick=i,
                seed=16 + n.serial,
                mode=1 if norm(v) > 0 else 4,
                velocity=v,
                heading=heading,
                xy=prev[:2],
                goal=path[goal],
                ref_hash=digest(n.ref),
            )
        )
    generated[-1] = generated[-2]
    blend = profile(len(body), [(0, 0), (start, 0), (start + 38, 1), (stop - 45, 1), (stop, 0)])
    out = body.copy()
    out[:, 7:19] += blend[:, None] * (generated[:, 7:19] - body[:, 7:19])
    return out, dict(
        provider=n.planner.get_providers(),
        sha=sha(NET / PLAN),
        input_gain=gain,
        plan=logs,
        peak_velocity_rad_s=50 * abs(np.diff(out[:, 7:19], axis=0)).max(),
        leg_delta_rms=np.sqrt(np.mean((out[:, 7:19] - body[:, 7:19]) ** 2)),
        planned_xy_p95=np.percentile(norm(generated[:, :2] - body[:, :2]), 95),
        planned_yaw_err_p95=np.percentile(abs(np.unwrap(yaw(generated[:, 3:7])) - face), 95),
    )
