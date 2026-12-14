"""Admission and fixed H04 hand-target regression tests. No simulation."""

from pathlib import Path
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.dataset import validate
from tools.training import select
from tools.review_washer import opening
from tools.washer import eligible, recover


class Intake(unittest.TestCase):
    def test_single_factor(self):
        src = np.arange(150 * 14, dtype="f").reshape(150, 14)
        measured = np.ones((50, 14))
        new = recover(src, measured)
        self.assertTrue(np.array_equal(src[:65], new[:65]))
        self.assertTrue(np.array_equal(src[-35:], new[-35:]))
        self.assertTrue(np.array_equal(src[:, :7], new[:, :7]))
        self.assertTrue(np.array_equal(0.5 * src[65:-35, 7:] + 0.5, new[65:-35, 7:]))
        self.assertEqual(src.dtype, new.dtype)
        with self.assertRaises(ValueError):
            recover(src, measured[:-1])

    def test_failure_cohort(self):
        miss = dict(accepted=False, physical=False, flags=[])
        excessive = dict(accepted=False, physical=True, flags=["grip_peak", "hand_rad"])
        self.assertTrue(eligible([miss, excessive]))
        self.assertFalse(eligible([miss, {**excessive, "flags": ["hand_rad", "external_peak"]}]))
        self.assertFalse(eligible([excessive, dict(accepted=True, physical=True, flags=[])]))
        self.assertFalse(eligible([miss]))

    def test_open_timeline(self):
        hand = np.zeros(150, int)
        hand[68:78] = 2
        body = np.zeros(150, bool)
        a = np.zeros(151)
        a[69:79] = np.arange(1, 11) * 0.08
        a[79:] = 0.8
        self.assertEqual(opening(a, 68, hand, body)["warnings"], [])
        self.assertAlmostEqual(
            opening(a, 68, hand, body)["opening_fraction_with_sampled_hand"], 1.0
        )
        a[60] = 0.1
        self.assertIn("motion_before_first_hand_force", opening(a, 68, hand, body)["warnings"])
        body[69] = True
        self.assertIn("other_body_touch_during_open", opening(a, 68, hand, body)["warnings"])
        self.assertIn(
            "no_sampled_hand_contact_before_open", opening(a, 68, hand * 0, body)["warnings"]
        )
        with self.assertRaises(ValueError):
            opening(a, 80, hand, body)
        a[-1] = 0.7
        with self.assertRaises(ValueError):
            opening(a, 68, hand, body)

    def test_training_exclusions(self):
        row = dict(
            source_sha256="abc",
            integration="abc",
            flags=[],
            frames=13,
            dataset="train/external/a",
            measured_hand=True,
        )
        good = dict(row, source_sha256="def", integration="ghi")
        outcome = select(
            [
                {**good, "flags": ["joints_rad"]},
                row,
                dict(row),
                dict(row, integration="zzz"),
                dict(row, source_sha256="ghi"),
                good,
            ]
        )
        self.assertEqual(outcome["frames"], 26)
        self.assertEqual(len(outcome["excluded"]), 4)
        validate(outcome["train"], 26)
        for change in [
            dict(proxy=True),
            dict(dataset="review/external/test"),
            dict(flags=["grip_peak"]),
            dict(start=1),
            dict(measured_hand=False),
        ]:
            with self.assertRaises(ValueError):
                validate([{**outcome["train"][0], **change}], 13)
        with self.assertRaises(ValueError):
            validate([outcome["train"][0], dict(outcome["train"][0], start=13, stop=26)], 26)


if __name__ == "__main__":
    unittest.main()
