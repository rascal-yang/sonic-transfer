"""No physics steps. Check retail bindings, bottom clearance, temporal and force gates."""

from pathlib import Path
import sys, unittest, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retail import build, ranked, project, score, clearance
from sonic_transfer.source import model
from adapters import cases
import numpy as np


class Basket(unittest.TestCase):
    def setUp(self):
        self.bottom = np.r_[np.zeros(70), np.full(50, 0.04)]
        self.v = np.full(120, 0.08)
        self.w = np.full(120, 0.25)
        self.force = np.zeros((480, 6))
        self.force[: 70 * 4, 5] = 1
        self.force[66 * 4 :: 4, 3] = 0.2

    def check(self):
        return score(self.bottom, self.v, self.w, self.force, 0.25)["errors"]

    def test_exact_boundary(self):
        self.assertEqual(self.check(), [])
        self.v[-50] += 0.0001
        self.assertEqual(self.check(), ["linear"])
        self.w[-1] += 0.001
        self.assertIn("angular", self.check())

    def test_grip_and_support(self):
        self.force[-1, 5] = 2.0
        self.assertEqual(self.check(), ["support"])
        self.force[-4:, 3] = 0.0
        self.force[-4:, 1] = 12.0
        self.assertIn("handle", self.check())
        self.force[0, 4] = 1.0
        self.assertIn("grasp_before_lift", self.check())

    def test_handle_only_not_a_lift(self):
        self.bottom[:] = 0
        self.assertEqual(self.check(), ["clearance"])
        self.bottom[:] = 0.05
        self.assertIn("reset", self.check())

    def test_basket_rotation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            r, q, b, h = build(p, 0)
            m = model(p)
            j = m.joint("R08_free").qposadr[0]
            x = np.tile(q, (2, 1))
            x[:, j + 2] += 0.05
            x[1, j + 3 : j + 7] = [np.cos(0.1), 0, np.sin(0.1), 0]
            v = clearance(m, x, r["deck"])
            self.assertAlmostEqual(v[0], 0.05, places=4)
            self.assertLess(v[1], 0.01)
            self.assertEqual(r["runtime_task"], "R03")
            self.assertEqual(len(h), len(b) - 1)
            self.assertEqual(r["closure"], 643)

    def test_momentary_tilt_and_terminal_tilt(self):
        from tools.review_basket import posture
        from runner import publishable

        with tempfile.TemporaryDirectory() as td:
            r, q, _, _ = build(Path(td), 0)
            m = model(Path(td))
            j = m.joint("R08_free").qposadr[0] + 3
            x = np.tile(q, (150, 1))

            def set_angle(i, deg):
                a = np.deg2rad(deg / 2)
                x[i, j : j + 4] = [np.cos(a), np.sin(a), 0, 0]

            set_angle(90, 44)
            self.assertFalse(posture(m, x)["warnings"])
            set_angle(90, 46)
            self.assertEqual(posture(m, x)["warnings"], ["basket.whole_deg"])
            set_angle(90, 0)
            set_angle(-50, 31)
            self.assertEqual(posture(m, x)["warnings"], ["basket.hold_deg"])
            self.assertFalse(
                publishable(dict(accepted=True, basket={}, basket_review=posture(m, x)))
            )
            self.assertFalse(publishable(dict(accepted=True, basket={})))
            set_angle(-50, 29)
            self.assertTrue(
                publishable(dict(accepted=True, basket={}, basket_review=posture(m, x)))
            )

    def test_shift_is_along_bar(self):
        with tempfile.TemporaryDirectory() as td:
            r, q, b, h = ranked(Path(td), 36)
            fake = np.ones((len(h), 2, 4, 3))
            delta = project(r, fake)
            self.assertAlmostEqual(r.pop("grip_axis_m"), -0.12)
            np.testing.assert_allclose(delta - project(r, fake), [-0.12, 0])
            self.assertEqual(r["elbow_rank"], 1)
            self.assertEqual(next(cases(["dojo:R02-36-bar"]))[1], ranked)


if __name__ == "__main__":
    unittest.main()
