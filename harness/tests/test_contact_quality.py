"""No integration. Verify material point motion, release checks and split boundaries."""

from pathlib import Path
import sys, unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.contact_quality import tangent_step, contact_motion, issues, ContactFrames, REPORT, read
from retail_closure import adapt


class ContactQuality(unittest.TestCase):
    def test_motion_not_center(self):
        z = np.array([[0.0, 0.0, 1.0]])
        R = Rotation.from_rotvec([0, 0.3, 0]).as_matrix()
        # rotating around a single stationary contact moves the center
        center = np.array([0.0, 0.0, 0.1])
        pivot = np.zeros((1, 3))
        self.assertAlmostEqual(tangent_step(pivot, z, center, np.eye(3), R @ center, R), 0.0)
        self.assertAlmostEqual(
            tangent_step(pivot, z, center, np.eye(3), R @ center + [0.02, 0, 0.01], R), 0.02
        )
        self.assertAlmostEqual(
            tangent_step(pivot, z, center, np.eye(3), center + [0, 0, 0.03], np.eye(3)), 0.0
        )

    def test_bounce(self):
        mask = np.array([1, 1, 0, 1, 1], bool)
        x = np.zeros((5, 3))
        x[:, 0] = [0, 0.01, 2, 1, 1.02]
        points = {t: (x[t : t + 1], np.array([[0.0, 0.0, 1.0]])) for t in (0, 3)}
        a = contact_motion(mask, points, (x, np.repeat(np.eye(3)[None], 5, axis=0)), 0, 4)
        self.assertEqual(a["intervals"], 2)
        self.assertAlmostEqual(a["tangent_m"], 0.03)

    def test_gates(self):
        segment = dict(intervals=4, samples=5, tangent_m=0.04)
        proof = dict(
            scope="free",
            lift=100,
            pickup=segment,
            deposit=segment,
            withdraw=segment,
            late=dict(observed=121, robot_ticks=0),
        )
        self.assertEqual(issues("redcan", proof), [])
        self.assertEqual(
            issues("bin", dict(proof, late=dict(observed=120, robot_ticks=1))),
            ["late_robot_contact"],
        )
        self.assertEqual(
            issues("basket", dict(proof, pickup=dict(segment, tangent_m=0.041))),
            ["pickup.tangent_m"],
        )
        self.assertEqual(
            issues("redcan", dict(proof, deposit=dict(segment, intervals=0))),
            ["deposit.unobserved"],
        )
        self.assertEqual(
            issues("redcan", dict(proof, withdraw=dict(segment, tangent_m=0.041))),
            ["withdraw.tangent_m"],
        )
        self.assertEqual(issues("marker", dict(proof, lift=None)), ["lift.unobserved"])
        self.assertEqual(issues("washer", {"scope": "fixture"}), [])
        with self.assertRaises(ValueError):
            issues("new_task", proof)
        with self.assertRaises(ValueError):
            issues("can", dict(proof, pickup=dict(segment, tangent_m=np.nan)))

    def test_real_reports(self):
        rows = read(REPORT)["rows"]
        for r in rows:
            self.assertEqual(r["keep"], not (r["motion_flags"] or r["flags"] or r["proxy"]))
        by_id = {r["source_id"]: r for r in rows}
        self.assertTrue(by_id["dojo_R02-43-blend08"]["keep"])
        self.assertIn("late_robot_contact", by_id["openhlm_redcan-32-route175"]["flags"])
        self.assertIn("deposit.tangent_m", by_id["openhlm_redcan-32-edge30"]["flags"])
        with patch("tools.contact_quality.signatures", return_value={}):
            with self.assertRaises(ValueError):
                ContactFrames()

    def test_blend_window(self):
        h = np.zeros((310, 14))
        measured = np.ones((210, 14)) * 2
        limit = np.tile([-1.0, 1.0], (7, 1))
        out = adapt(h, measured, 125, 0.08, limit)
        np.testing.assert_array_equal(out[:, :7], h[:, :7])
        np.testing.assert_array_equal(out[:179], h[:179])
        np.testing.assert_allclose(out[190:, 7:], 0.08)
        self.assertTrue(np.all(np.diff(out[:, 7]) >= 0))
        self.assertTrue(np.all(h == 0))


if __name__ == "__main__":
    unittest.main()
