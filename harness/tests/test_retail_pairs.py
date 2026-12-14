"""Protect phase alignment and raw reference provenance on smoothing."""

from pathlib import Path
import sys, unittest, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.retail_smooth import build, parent, smooth
from sonic_transfer.common import sha


class RetailPair(unittest.TestCase):
    def test_exact_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            row, q, b, h = build(out, 9, 20)
            t = 65 + row["closure"]
            p = parent(9)
            with np.load(p / "input.npz") as src:
                np.testing.assert_array_equal(src["initial"], q)
                np.testing.assert_array_equal(src["hands"], h)
                np.testing.assert_array_equal(src["body"][: t + 13], b[: t + 13])
                np.testing.assert_array_equal(src["body"][:, :29], b[:, :29])
                self.assertFalse(np.array_equal(src["body"][t + 13 :, 29:], b[t + 13 :, 29:]))
                self.assertTrue(np.all(b[-36:, 29:] == b[-37, 29:]))
                self.assertEqual(sha(p / "reference.npz"), sha(out / "reference.npz"))
                self.assertEqual(sha(p / "scene.xml"), sha(out / "scene.xml"))

    def test_wrong_time(self):
        with self.assertRaises(ValueError):
            smooth(np.zeros((120, 36)), 100, 20)

    def test_hand_opening_only(self):
        from tools.retail_start import build as opening, BASE

        with tempfile.TemporaryDirectory() as td:
            p = BASE / "cases/dojo_R02-48-bar"
            r, q, b, h = opening(Path(td), 48)
            with np.load(p / "input.npz") as old:
                np.testing.assert_array_equal(old["body"], b)
                np.testing.assert_array_equal(old["initial"], q)
                np.testing.assert_array_equal(old["hands"][115:], h[115:])
                self.assertFalse(np.array_equal(old["hands"][:115], h[:115]))
            np.testing.assert_array_equal(h[0], np.zeros(14))
            np.testing.assert_array_equal(h[64], h[65])
            self.assertEqual(r["closure"], 276)
            self.assertEqual(sha(p / "scene.xml"), sha(Path(td) / "scene.xml"))
            self.assertEqual(sha(p / "reference.npz"), sha(Path(td) / "reference.npz"))

    def test_force_phase(self):
        from retail import force_timing

        f = np.zeros((4 * 300, 5))
        f[4 * 99, 0] = 2
        f[4 * 134 + 3, 0] = 15
        f[4 * 135, 0] = 7
        f[-201, 1] = 44
        f[-200, 1] = 3
        d = force_timing(f, 100)
        self.assertEqual(d["grip_N"], dict(approach=2, closure=15, lift_and_hold=7))
        self.assertEqual(d["peak_step"], 3)
        self.assertEqual(d["from_closure"], 34)
        self.assertEqual(d["last_second_external_N"], 3)


if __name__ == "__main__":
    unittest.main()
