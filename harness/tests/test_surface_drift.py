from pathlib import Path
import sys, unittest
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surface_drift import compensate, drift
from clearance import profile


class Drift(unittest.TestCase):
    def test_no_invented_lift(self):
        from tools.soap_sliding import phases

        meta = dict(closure=35, release=235)
        spans = phases(meta, None, 400)
        self.assertEqual(spans[1], ("manipulation_without_confirmed_lift", 100, 300))
        self.assertEqual(len(spans), 3)
        self.assertEqual(phases(meta, 150, 400)[2], ("carry_and_lower", 150, 300))
        with self.assertRaises(ValueError):
            phases(meta, 350, 400)

    def test_static_support_no_flight_bridge(self):
        m = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="table"><geom type="box" size="1 1 .1"/></body>
          <body name="test"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        </worldbody></mujoco>""")
        x = np.tile(m.qpos0, (6, 1))
        x[:, 2] = 0.1499
        x[2, 2] = 0.30
        x[:, 0] = [0, -0.012, 0.3, 0.4, 0.41, 0.395]
        active, d, s = drift(m, x, "test", "table")
        np.testing.assert_array_equal(active, [True, True, False, True, True, True])
        np.testing.assert_allclose(d[:, 0], [0, -0.012, 0, 0, 0.01, -0.015], atol=1e-10)
        self.assertAlmostEqual(s.sum(), 0.037)
        self.assertRaises(ValueError, drift, m, x, "table", "test")

    def test_residual_is_opposite_drift_and_anchor_preserves_travel(self):
        steps = np.zeros((340, 3))
        active = np.ones(340, dtype=bool)
        active[15:60] = False
        steps[80:160, 0] = -0.0005
        for a in [0, 0.5, 0.95]:
            knots, axis, data = compensate(active, steps, 24, 240, 0.6, a)
            trajectory = profile(len(steps), knots)[:, None] * axis
            np.testing.assert_allclose(trajectory[55, 0], -0.024 * (1 - a), atol=1.0e-6)
            np.testing.assert_allclose(trajectory[240, 0], 0.024 * a, atol=1.0e-6)
            self.assertTrue(np.all(trajectory[:25] == 0) and np.all(trajectory[304:] == 0))
            self.assertEqual(data["touchdown"], 60)
        self.assertRaises(ValueError, compensate, active, np.zeros_like(steps), 24, 240, 0.6)
        self.assertRaises(ValueError, compensate, active, steps, 55, 240, 0.6)

    def test_diagnostic_spans_partition_total(self):
        from unittest.mock import patch
        from surface_drift import contact_windows

        n = 1472
        active = np.ones(n, bool)
        steps = np.zeros((n, 3))
        s = np.zeros(n)
        s[[886, 887, 1014, 1106, 1161, 1379]] = np.arange(1, 7) * 0.001
        row = dict(closure=821, release=1313, target="H_soap")
        with patch("surface_drift.drift", return_value=(active, steps, s)):
            spans = contact_windows(None, steps, row, {"pickup": {"tangent_m": s.sum()}})
            np.testing.assert_allclose([v["slide_m"] for v in spans], np.arange(1, 7) * 0.001)
            with self.assertRaises(ValueError):
                contact_windows(None, steps, row, {"pickup": {"tangent_m": 0}})
