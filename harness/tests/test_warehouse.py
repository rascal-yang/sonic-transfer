"""No integration. Check the door scene, crossing logic, archived successes and false positives."""

import itertools
import sys
from pathlib import Path
import unittest
import numpy as np
import mujoco as mj

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from warehouse import LEAF, JOINT, GRIP, HANDLE, score, bounds, model, read, sources
from warehouse_phase import projection, path as early
from runner import publishable
from tools.review_warehouse import review
from tools.dataset import validate


class Door(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ok = early.parents[3] / "20261214_0234_humano_replay/cases/dojo_I04-0-reset/try05"
        cls.m = model(cls.ok.parent)
        with np.load(cls.ok / "frames.npz") as z:
            cls.x = z["qpos"]

    def test_scene(self):
        self.assertEqual(len(sources()), 7)
        m = self.m
        self.assertAlmostEqual(m.body(LEAF).mass[0], 21.1)
        np.testing.assert_allclose(m.joint(JOINT).range, [0, np.deg2rad(92)])
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        np.testing.assert_allclose(d.geom(HANDLE).xpos, GRIP)

    def test_geometry(self):
        m = self.m
        ids = np.flatnonzero(
            (m.body_rootid[m.geom_bodyid] == m.body("pelvis").id)
            & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )
        a = m.geom_aabb[ids]
        corners = a[:, None, :3] + a[:, None, 3:] * np.array(
            list(itertools.product([-1, 1], repeat=3))
        )
        d = mj.MjData(m)
        x = self.x[[0, 668, 1131, -1]]
        for q, expected in zip(x, bounds(m, x)):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            v = d.geom_xpos[ids, None] + corners @ d.geom_xmat[ids].reshape(-1, 3, 3).transpose(
                0, 2, 1
            )
            np.testing.assert_allclose(
                expected, [v[:, :, 0].min(), v[:, :, 0].max(), v[:, :, 1].min()], atol=1e-10
            )

    def check(self, **changes):
        n = 220
        i = np.arange(n)
        p = np.where(i < 130, -0.2, 0.3)
        args = dict(
            pelvis=p,
            plane=p - 0.15,
            aperture=i >= 0,
            angle=(i >= 90) * 0.7,
            vel=np.zeros(n),
            contacts=np.repeat(((i >= 72) & (i <= 74))[:, None], 4, axis=0),
        )
        args.update(changes)
        return score(**args)["warnings"]

    def test_crossing(self):
        self.assertFalse(self.check())
        self.assertIn("no_controlled_crossing", self.check(aperture=np.zeros(220, bool)))
        self.assertIn("not_fully_through", self.check(plane=np.full(220, 0.0799)))
        self.assertIn("not_settled", self.check(vel=np.r_[np.zeros(219), 0.0801]))

    def test_mechanism(self):
        self.assertIn("no_early_handle_contact", self.check(contacts=np.zeros((880, 1))))
        self.assertIn(
            "no_sustained_opening", self.check(angle=np.r_[np.zeros(90), np.ones(49), np.zeros(81)])
        )
        self.assertIn("no_early_handle_contact", self.check(angle=np.ones(220) * 0.7))

    def test_replay(self):
        a = read(self.ok / "replay.json")
        self.assertTrue(a["certified"] and a["exact"] and all(a["matched"].values()))
        self.assertEqual([a[k] for k in ("copied", "mixed", "same_float32_bytes")], [0, 0, 0])
        with np.load(self.ok.parent / "reference.npz") as z:
            r = review(self.ok, self.m, self.x, z["measured"], a)
        self.assertEqual(r["aligned_ticks"], 18)
        self.assertTrue(publishable(dict(a, handle_phase=r)))

    def test_premature_swing(self):
        a = read(early / "replay.json")
        self.assertTrue(a["certified"] and a["exact"])
        r = projection()
        self.assertEqual(len(r["sites"]), 13)
        self.assertEqual(r["review"]["aligned_ticks"], 0)
        self.assertGreater(r["review"]["angle_at_grip"], 0.85)
        self.assertFalse(publishable(dict(a, handle_phase=r["review"])))

    def test_manifest(self):
        row = next(r for r in read(here / "training.json")["train"] if r["task"] == "warehouse")
        n = row["frames"]
        row.update(start=0, stop=n)
        validate([row], n)
        row["warehouse"]["aligned_indices"] = []
        with self.assertRaises(ValueError):
            validate([row], n)


if __name__ == "__main__":
    unittest.main()
