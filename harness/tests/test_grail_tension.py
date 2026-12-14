"""Verify the two single-factor controls offline against archived Dex3 inputs."""

import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grail_tension import build, commands, parent, read, sha


class BottleClosing(unittest.TestCase):
    def test_only_gain_after_initial_contact(self):
        for key in ("beer_6__002", "beer_9__006"):
            p = parent(key)
            with tempfile.TemporaryDirectory() as out, np.load(p / "input.npz") as z:
                r, q, b, h = build(Path(out), key, 82)
                self.assertEqual(sha(p / "scene.xml"), sha(Path(out) / "scene.xml"))
                self.assertEqual(sha(p / "reference.npz"), sha(Path(out) / "reference.npz"))
                self.assertTrue(np.array_equal(z["initial"], q))
                self.assertTrue(np.array_equal(z["body"], b))
                raw = z["hands"]
                k = r["closure"] + 65
                self.assertTrue(np.array_equal(raw[: k + 17], h[: k + 17]))
                self.assertTrue(np.array_equal(raw[:, :7], h[:, :7]))
                np.testing.assert_allclose(h[k + 46 :, 7:], raw[k + 46 :, 7:] * (82 / 75))
                np.testing.assert_allclose(h[k + 31, 7:], raw[k + 31, 7:] * (78.5 / 75))

    def test_cubic_duration(self):
        key = "beer_6__002"
        with tempfile.TemporaryDirectory() as out, np.load(parent(key) / "input.npz") as z:
            r, _, _, h = build(Path(out), key, 75, 20)
            raw = z["hands"]
            k = r["closure"] + 65
            self.assertTrue(np.array_equal(raw[:, :7], h[:, :7]))
            self.assertTrue(np.array_equal(raw[: k - 9], h[: k - 9]))
            self.assertTrue(np.array_equal(raw[k + 10 :], h[k + 10 :]))
            np.testing.assert_allclose(h[k], raw[k])
            np.testing.assert_allclose(h[k - 5, 7:], raw[-1, 7:] * 0.15625)
            self.assertLess(h[k + 5, 10], raw[k + 5, 10])
            with self.assertRaisesRegex(Exception, "mixed interventions"):
                commands(raw, dict(r, late_gain_pct=82))
            with self.assertRaisesRegex(Exception, "unexpected closure"):
                commands(raw, dict(r, closure=0))
