"""No solver steps. Paired hand correction must preserve every other reference field."""

import sys, unittest, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.faucet_hand import blend, build, parent, ASSETS
from sonic_transfer.common import sha


class MatchedHand(unittest.TestCase):
    def test_window_and_range(self):
        x = np.ones((102, 14))
        y = np.full((2, 14), 0.25)
        y[-1, 7:] = -5
        z = blend(x, y, np.tile([-0.5, 1], (7, 1)))
        np.testing.assert_array_equal(z[:65], x[:65])
        np.testing.assert_array_equal(z[:, :7], x[:, :7])
        np.testing.assert_array_equal(z[65, 7:], 0.625)
        np.testing.assert_array_equal(z[66:, 7:], -0.5)
        self.assertTrue(np.all(x == 1))

    def test_alignment(self):
        x = np.ones((102, 14))
        for y in [np.full((2, 14), np.nan), np.zeros((3, 14)), np.zeros((2, 7))]:
            with self.assertRaises(ValueError):
                blend(x, y, np.tile([-0.5, 1], (7, 1)))
        x[-1, 7:] = 0.0
        with self.assertRaises(ValueError):
            blend(x, np.zeros((2, 14)), np.tile([-0.5, 1], (7, 1)))

    def test_both_parent_paths(self):
        for ep in (543, 545, 589):
            p = parent(ep)
            with tempfile.TemporaryDirectory() as d, np.load(p / "input.npz") as before:
                out = Path(d)
                row, q, b, h = build(out, ep)
                self.assertEqual(row["hand_parent"], str(p))
                for k in ASSETS:
                    self.assertEqual(sha(p / k), sha(out / k))
                np.testing.assert_array_equal(before["initial"], q)
                np.testing.assert_array_equal(before["body"], b)
                np.testing.assert_array_equal(before["hands"][:65], h[:65])
                np.testing.assert_array_equal(before["hands"][:, :7], h[:, :7])
                self.assertTrue(np.any(before["hands"][:, 7:] != h[:, 7:]))
                self.assertTrue(np.all(h[-36:] == h[-1]))
        with self.assertRaises(ValueError):
            parent(539)
