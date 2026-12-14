"""Calibration and fixed-tape placement for right-handed can grasping."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

from .common import BODY, CALIBRATION_TAIL, PRE, TAIL, indices, require, rot
from .source import wrid

ROLLS = (0.36, 0.21, 0.49)


def pocket(r):
    return r["tips"][:, 0] * 0.50 + r["tips"][:, 1] * 0.25 + r["tips"][:, 2] * 0.25


def ramp(u, start, end):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip((u - start) / (end - start), 0, 1))


def grasp_center(r, close):
    ix = PRE + close + 11
    return np.median(pocket(r)[ix - 3 : ix + 4], axis=0)


def correction(m, initial, prev, r, stage, close):
    """Apply a damped wrist correction using measured post-step Jacobians."""
    n = len(r["qpos"])
    u = np.arange(n) - PRE
    cl = close
    require(1 <= stage <= 3 and len(prev) == n + 1, "Incomplete calibration trace or bad stage")
    center = grasp_center(r, cl)
    goal = initial[50:53] + np.array([0, 0, 0.002])
    offs = np.clip(goal - center, -0.12, 0.12)
    delta = ramp(u, cl - 70, cl - 14)[:, None] * offs
    delta[:, 2] += ([0.058, 0.018, 0.01][stage - 1]) * ramp(u, cl + 10, cl + 37)
    if stage == 1:
        delta[:, 2] += 0.036 * ramp(u, cl - 78, cl - 40) * (1 - ramp(u, cl - 40, cl + 3))
    d = mj.MjData(m)
    js = indices(m, BODY)[22:]
    w = wrid(m)
    jp = np.empty((3, m.nv))
    jr = jp.copy()
    diff = []
    for k in range(n):
        d.qpos[:] = r["qpos"][k]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_jac(m, d, jp, jr, r["wrist"][k, 7:].copy(), w)
        jac = np.vstack([jp[:, js - 1], 0.13 * jr[:, js - 1]])
        dx = jac.T @ np.linalg.solve(jac @ jac.T + 0.002 * np.eye(6), np.r_[delta[k], np.zeros(3)])
        diff.append(np.clip(dx, -0.40, 0.40))
    out = prev.copy()
    lim = m.jnt_range[m.dof_jntid[js - 1]]
    out[:-1, 29:36] = np.clip(out[:-1, 29:36] + gf(np.array(diff), 3, axis=0), *lim.T)
    if stage == 1:
        out[:-1, 22] -= 0.20 * ramp(u, -60, -12)
        out[:-1, 23] += 0.17 * ramp(u, -60, -12)
    out[-1] = out[-2]
    return out, dict(reference_center=center, desired_center=goal, translation=offs)


def calibrated_initial(initial, trace, close):
    """Reconstruct the G6 calibration seed from the measured fingertips."""
    q = initial.copy()
    q[50:52] = grasp_center(trace, close)[:2] + np.array([-0.01, 0.01])
    return q


def close_hand(original, close):
    hand = original.copy()
    cl = PRE + close
    k = np.arange(len(hand))
    target = np.array([0.54, 0.00, -0.55, 0.72, 1.03, 0.84, 0.88])
    start = cl - 13
    end = cl + 12
    s0 = ramp(k, start, end)[:, None]
    hand[start:, 7:] = hand[start, 7:] * (1 - s0[start:]) + s0[start:] * target
    return hand


def extend(x):
    return np.vstack([x, np.tile(x[-1], (TAIL - CALIBRATION_TAIL, 1))])


def tighten(h, close):
    hand = extend(h)
    start = PRE + close + 8
    add = np.array([0, -0.09, -0.16, 0.04, 0.24, 0.04, 0.24])
    hand[:, 7:] += ramp(np.arange(len(hand)), start, start + 23)[:, None] * add
    return hand


def clearance(body, roll):
    pose = extend(body)
    pose[:, 23] += roll * ramp(np.arange(len(pose)), 20, 100)
    return pose


def placements(q, original, close, template_wrist, measured_wrist):
    """Transport the template object in wrist coordinates. Keep Z and orientation fixed."""
    anchor = PRE + close + 5
    idx = slice(anchor - 7, anchor + 5)
    x = measured_wrist[idx]
    r0 = template_wrist[idx]
    require(len(x) == len(r0) == 12, "Incomplete contact window")
    pts = ((rot(x[:, 3:7]) * rot(r0[:, 3:7]).inv()).apply(q[50:53] - r0[:, :3]) + x[:, :3])[:, :2]
    center = np.median(pts, axis=0)
    offsets = (
        np.array([[1, 0], [0, -1], [-1, 0], [1, -1], [-1, -1], [0, 1], [1, 1], [-1, 1]]) * 0.01
    )
    return np.vstack([center, original[50:52], center + offsets])
