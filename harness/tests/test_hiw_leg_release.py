"""Source clocks, left-hand isolation and phase diagnostics, no physics."""

import unittest
import numpy as np
from hiw_release import CASE, shift
from hiw_clearance import phases
from sonic_transfer.common import read, BODY


class Timing(unittest.TestCase):
    def test_delay(self):
        with np.load(CASE / "input.npz") as z:
            h = z["hands"]
        r = read(CASE / "profile.json")
        release = r["release"] + 65
        for d in (4, 8):
            out = shift(h, r["release"], d)
            np.testing.assert_array_equal(out[: release - 12], h[: release - 12])
            np.testing.assert_array_equal(out[:, 7:], h[:, 7:])
            np.testing.assert_array_equal(
                out[release - 14 + d : release + 12 + d, :7], h[release - 14 : release + 12, :7]
            )
            np.testing.assert_array_equal(out[release + 12 + d :], h[release + 12 + d :])
            self.assertEqual(np.flatnonzero(out[:, 1] > 0.273)[-1] + 1, release + d)
        with self.assertRaises(ValueError):
            shift(h, r["release"], 11)
        with self.assertRaises(ValueError):
            shift(h, r["release"] - 65, 4)

    def test_phases(self):
        r = read(CASE / "profile.json")
        with np.load(CASE / "reference.npz") as z:
            diff = np.zeros((len(z["pose"]), 29))
        diff[310, 3] = 1.2
        diff[311, 3] = -1.2
        result = phases(diff, r)
        self.assertEqual([v["start"] for v in result], [65, 204, 270, 370, 495, 615, 718, 783])
        self.assertEqual(result[-1]["stop"], 65 + len(diff))
        self.assertEqual(sum(v["ticks_over"] for v in result), 2)
        self.assertEqual(result[3]["main"][0]["name"], BODY[3])
        self.assertEqual(result[3]["main"][0]["bias"], 0)
        self.assertEqual(result[3]["peak_tick"], 375)
