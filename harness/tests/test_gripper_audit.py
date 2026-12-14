"""Offline replay diagnostics. No simulation steps."""

import unittest
import numpy as np
from tools.gripper_audit import edges, signals
from hiw_align import CASE, HIP_CASE, HIP_ROOT, aligned, clear_hip
from sonic_transfer.common import read
from sonic_transfer.source import model


class Grip(unittest.TestCase):
    def test_invalid_events(self):
        for s in ([], [1, 0, 0], [0, 1, 0, 1, 0], [0, 1, np.nan, 0], [0, 1, 1], np.zeros((5, 2))):
            with self.assertRaises(ValueError):
                edges(s)

    def test_delayed_release(self):
        p = np.zeros(150)
        p[20:100] = 1
        for side in (0, 1):
            cmd = np.zeros((150, 7))
            cmd[20:108] = np.array([0, 0.7, 0.7, -1, -1.5, -1, -1.5]) * (
                0.78 if side == 0 else -0.78
            )
            actual = np.roll(cmd, 4, axis=0)
            events = signals(cmd, actual, p, side, 0.78, 8)
            self.assertEqual(events["measured_source"], [85, 165])
            self.assertEqual(events["command"], [85, 173])
            self.assertEqual(events["execution_minus_source_ms"], [80, 240])
            with self.assertRaises(ValueError):
                signals(cmd, actual, p, side, 0.78, 0)
            cmd[40, 0] += 0.01
            with self.assertRaises(ValueError):
                signals(cmd, actual, p, side, 0.78, 8)

    def test_only_left_arm_in_two_disjoint_windows(self):
        child = HIP_ROOT.parent / "20261214_0821_humano_replay/cases/hiw_8-11-hip24"
        for source, target, fn, mm, lo, hi in [
            (CASE, HIP_CASE, aligned, 20, 638, 776),
            (HIP_CASE, child, clear_hip, 24, 490, 614),
        ]:
            with np.load(source / "input.npz") as raw, np.load(target / "input.npz") as saved:
                body = raw["body"]
                out, _ = fn(model(source), read(source / "profile.json"), body, mm)
                changed, j = np.where(out != body)
                self.assertTrue(changed.size and changed.min() > lo and changed.max() < hi)
                self.assertTrue(j.min() >= 22 and j.max() < 29)
                np.testing.assert_array_equal(out, saved["body"])
                for key in ("initial", "hands"):
                    np.testing.assert_array_equal(raw[key], saved[key])
