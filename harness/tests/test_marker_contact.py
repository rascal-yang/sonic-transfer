"""Static regression of time-aligned pen contacts and the continuation candidate."""

import sys, tempfile, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marker_contact import SEEDS, template, fit, sites, model, read, BASES, fine
from marker_height import height, gentle_seed, parent, target, adjust
from tools.marker_resume import build, anchor, require


class MarkerContacts(unittest.TestCase):
    def test_identity(self):
        for trial in SEEDS:
            p = trial.parent
            with np.load(trial / "frames.npz") as data:
                ref = template(trial)
                result = fit(model(p), data["qpos"], 65 + read(p / "profile.json")["closure"], ref)
                np.testing.assert_allclose(result["xy"], ref["initial_xy"], atol=1e-11, rtol=0)
                self.assertLess(result["rms_m"], 1e-11)
                self.assertTrue(15 < min(k["tick"] for k in ref["points"]) < 30)

    def test_sites(self):
        fits = [dict(xy=[2.0, 1.0], rms_m=0.01), dict(xy=[1.0, 1.0], rms_m=0.02)]
        xy = sites(fits[::-1], np.zeros(2))
        self.assertEqual(xy[:2], [[2.0, 1.0], [1.0, 1.0]])
        self.assertEqual(len({tuple(x) for x in xy}), 13)
        self.assertEqual(len(sites([fits[1]] * 2, np.zeros(2))), 13)

    def test_ik_and_timing(self):
        for ep, kind in [(26, "depth"), (35, "depth"), (22, "approach"), (37, "approach")]:
            c = parent(ep)
            prof = target(c, kind, 75 if kind == "depth" else 100)
            with np.load(c / "input.npz") as z:
                b = z["body"]
                new, _ = adjust(model(c), b, prof)
            self.assertFalse(np.array_equal(new, b))
            np.testing.assert_array_equal(new[:, :29], b[:, :29])
            lo, _, _, hi = prof["ticks"]
            np.testing.assert_array_equal(new[: lo + 1], b[: lo + 1])
            np.testing.assert_array_equal(new[hi:], b[hi:])
            self.assertEqual(prof["shift_m"] < 0, kind == "depth")

    def test_refinement(self):
        c = BASES["gentle-surface"] / "cases/dojo_O03-16-gentle-surface"
        profile = fine(c, 2)
        self.assertEqual(profile["parent"], "try05")
        self.assertEqual(len(profile["offsets"]), 13)

    def test_rejection(self):
        with tempfile.TemporaryDirectory() as t:
            r, q, b, h = build(Path(t), 35)
            self.assertEqual(r["skip_sites"], 1)
            self.assertFalse(r["prior_geometry"]["final_opposition"])
            with np.load(anchor(35) / "input.npz") as z:
                for key, v in [("initial", q), ("hands", h), ("body", b)]:
                    np.testing.assert_array_equal(z[key], v)
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            build(Path(t), 26)

    def test_publish(self):
        from runner import publishable

        self.assertFalse(
            publishable(
                {
                    "accepted": True,
                    "marker_geometry": {"warnings": ["terminal_marker_contact_review"]},
                }
            )
        )
        self.assertTrue(publishable({"accepted": True, "marker_geometry": {"warnings": []}}))

    def test_thumb_command(self):
        from tools.marker_resume import thumb

        with np.load(anchor(35) / "input.npz") as z:
            h = z["hands"]
            v = thumb(h, 4)
            np.testing.assert_array_equal(h[:-25], v[:-25])
            np.testing.assert_array_equal(h[:, :8], v[:, :8])
            np.testing.assert_array_equal(h[:, 9:], v[:, 9:])
            np.testing.assert_allclose(v[-11:, 8], h[-11:, 8] - 0.04)
            self.assertTrue(np.all(np.diff(v[:, 8] - h[:, 8]) <= 1e-10))
