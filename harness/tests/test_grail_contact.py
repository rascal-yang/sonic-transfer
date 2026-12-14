"""No dynamics. Check contact registration and failed-tape guards."""

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grail_contact import SEEDS, template, fit, read, seed, build, project, model, digest


class BottleSurface(unittest.TestCase):
    def test_contact_identity_and_translation(self):
        for trial in SEEDS.values():
            m = model(trial.parent)
            k = read(trial.parent / "profile.json")["closure"] + 65
            tmpl = template(trial)
            with np.load(trial / "frames.npz") as frames:
                x = frames["qpos"]
            for delta in ([0.0, 0.0, 0.0], [-0.025, 0.038, 0.022]):
                moved = x.copy()
                moved[:, :3] += delta
                f = fit(m, moved, k, tmpl)
                np.testing.assert_allclose(f["xy"], tmpl["initial_xy"] + delta[:2], atol=1e-10)
                self.assertAlmostEqual(f["delta_z_m"], delta[-1], places=9)
                self.assertAlmostEqual(f["rms_m"], abs(delta[-1]), places=9)

    def test_reject_different_tape(self):
        with tempfile.TemporaryDirectory() as out:
            r, q, b, h = build(Path(out), "beer_9__006")
            for arr, field in ((q, "initial_sha"), (b, "body_sha"), (h, "hand_sha")):
                self.assertEqual(digest(arr), r[field])
            prior = read(Path(r["surface_parent"]) / "try00/result.json")
            with self.assertRaisesRegex(Exception, "different direct tape"):
                project(Path(out), None, r, None, dict(prior, token_sha="changed"))

    def test_unverified_mesh(self):
        with self.assertRaisesRegex(Exception, "unverified bottle family"):
            seed("beer_6__001")
