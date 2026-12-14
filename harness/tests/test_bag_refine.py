"""Regression of source-clock arm correction, independent of dynamics."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag_refine import BASE, TRIAL, build, plan, model, fidelity, read, sha


class ArmReview(unittest.TestCase):
    def test_certified_reference(self):
        with np.load(BASE / "reference.npz") as ref, np.load(TRIAL / "frames.npz") as trace:
            out = fidelity(model(BASE), ref, trace["qpos"])
        self.assertAlmostEqual(out["metrics"]["arm_rad"]["left"]["p95"], 0.26878355, places=6)
        self.assertAlmostEqual(out["metrics"]["wrist_m"]["left"]["p95"], 0.12859522, places=6)
        self.assertEqual(set(out["flags"]), {"review_only", "wrist_m.left.p95", "arm_rad.left.p95"})

    def test_windows(self):
        p = read(BASE / "profile.json")
        m = model(BASE)
        with np.load(BASE / "input.npz") as z:
            b = z["body"]
            combined = plan(m, b, p, 25)
            late = plan(m, b, p, 25, True)
            np.testing.assert_array_equal(combined[:322], b[:322])
            np.testing.assert_array_equal(combined[548:1013], b[548:1013])
            self.assertFalse(np.array_equal(combined[400:460], b[400:460]))
            np.testing.assert_array_equal(late[:1013], b[:1013])
            np.testing.assert_array_equal(late[1013:], combined[1013:])
            self.assertFalse(np.array_equal(late[1200:1300], b[1200:1300]))
            for a in (combined, late):
                np.testing.assert_array_equal(a[1390:], b[1390:])
                np.testing.assert_array_equal(a[:, :22], b[:, :22])
                np.testing.assert_array_equal(a[:, 29:], b[:, 29:])

    def test_unchanged_reset(self):
        with tempfile.TemporaryDirectory() as tmp, np.load(BASE / "input.npz") as z:
            c = Path(tmp)
            r, q, _, h = build(c, 55, True)
            self.assertTrue(r["proxy"] and r["release_review_required"])
            self.assertEqual(sha(c / "scene.xml"), sha(BASE / "scene.xml"))
            np.testing.assert_array_equal(z["initial"], q)
            np.testing.assert_array_equal(z["hands"], h)
