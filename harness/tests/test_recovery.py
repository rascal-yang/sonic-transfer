"""Offline regression tests for single-factor recovery and independent motion filtering."""

import unittest, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from grail_rescue import prev, candidates, build, read
from tools.precision import aggregate, angle_deg, flags, subset, LIMITS, here
from adapters import cases


class TestRecovery(unittest.TestCase):
    def test_cohorts(self):
        c = dict(candidates())
        self.assertEqual(sum(e["rule"] == "edge" for e in c.values()), 5)
        self.assertEqual(sum(e["rule"] == "hold80" for e in c.values()), 6)
        self.assertEqual(c["beer_9__002"]["reason"], "already certified")
        for k, e in c.items():
            if e["rule"] == "edge":
                self.assertAlmostEqual(e["center_y"] + e["dy"] + e["radius"] + 0.02, e["edge_y"])
                self.assertGreater(e["center_drop_m"], 0.15)
            if e["rule"] == "hold80":
                self.assertGreaterEqual(e["best_quality_lift_ticks"], 10)

    def test_switch(self):
        for k, r in [("beer_9__001", "edge"), ("beer_9__006", "hold80")]:
            name, fn, args = next(cases(["grail:" + k + "-" + r]))
            self.assertEqual(name, "grail_" + k + "-" + r)
            with tempfile.TemporaryDirectory() as td, np.load(prev(k) / "input.npz") as z:
                row, q, b, h = fn(Path(td), *args)
                if r == "edge":
                    self.assertTrue(np.array_equal(h, z["hands"]))
                    self.assertAlmostEqual(q[1] - z["initial"][1], row["rescue"]["dy"])
                    self.assertTrue(np.array_equal(np.delete(q, 1), np.delete(z["initial"], 1)))
                    self.assertTrue(np.allclose(b[:, 1] - z["body"][:, 1], row["rescue"]["dy"]))
                    self.assertTrue(np.array_equal(np.delete(b, 1, 1), np.delete(z["body"], 1, 1)))
                else:
                    self.assertTrue(
                        np.array_equal(q, z["initial"]) and np.array_equal(b, z["body"])
                    )
                    self.assertTrue(np.array_equal(h[:, :7], z["hands"][:, :7]))
                    self.assertTrue(np.array_equal(h[:, 7:], z["hands"][:, 7:] * (0.8 / 0.75)))

    def test_ineligible(self):
        for k, r in [("beer_9__002", "edge"), ("beer_9__001", "hold80"), ("beer_9__006", "edge")]:
            with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
                build(Path(td), k, r)


class TestPrecision(unittest.TestCase):
    def test_held_target(self):
        from tools.precision import bottle_flags, BOTTLE_LIMITS

        row = dict(task="bottle", bottle=BOTTLE_LIMITS.copy())
        self.assertEqual(bottle_flags(row), [])
        row["bottle"]["max_axis_error_rad"] += 1e-5
        self.assertEqual(bottle_flags(row), ["bottle.max_axis_error_rad"])
        row["bottle"]["max_height_error_m"] = np.nan
        with self.assertRaises(ValueError):
            bottle_flags(row)

    def test_delayed(self):
        from grail_pose import delayed, parent

        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            k = "beer_9__001"
            r, q, b, h = delayed(path, k)
            p = parent(k)
            n = read(path / "ik.json")["start"]
            self.assertEqual(r["matched_position"], read(p / "plan.json")["offset"])
            self.assertEqual(n, 375 + 46)
            with np.load(p.parent / "input.npz") as z:
                self.assertTrue(np.array_equal(h, z["hands"]))
                self.assertTrue(np.array_equal(q, z["initial"]))
                self.assertTrue(np.array_equal(b[: n + 1], z["body"][: n + 1]))
                self.assertTrue(np.array_equal(b[:, :-7], z["body"][:, :-7]))
                self.assertGreater(np.abs(b - z["body"]).max(), 0.05)

    def test_rotation(self):
        a = Rotation.from_euler("z", [179, 0, 0, 0], degrees=True).as_matrix()
        b = Rotation.from_euler("z", [-179, 0, 180, -60], degrees=True).as_matrix()
        self.assertTrue(np.allclose(angle_deg(a, b), [2, 0, 180, 60]))

    def test_side(self):
        v = {name: np.zeros((100, 2)) for name in LIMITS}
        v["rotation_deg"][12, 0] = 48
        v["arm_rad"][:, 1] = 0.22
        g = aggregate(v)
        self.assertEqual(g["rotation_deg"]["left"]["peak_frame"], 77)
        self.assertEqual(flags(g), ["rotation_deg.left.maximum", "arm_rad.right.p95"])
        g.pop("hand_rad")
        self.assertIn("hand_rad.unavailable", flags(g))
        self.assertIn("review_only", flags(g, True))

    def test_subset(self):
        rows = read(here / "training.json")["train"][:3]
        g = aggregate({name: np.zeros((1, 2)) for name in LIMITS})
        bad = aggregate({name: np.ones((1, 2)) for name in LIMITS})
        evidence = [
            dict(
                metrics=m,
                flags=flags(m),
                proxy=False,
                frames=r["frames"],
                integration=r["integration"],
            )
            for r, m in zip(rows, [g, bad, g], strict=True)
        ]
        selected, n = subset(rows, evidence)
        self.assertEqual(len(selected), 2)
        self.assertEqual(n, rows[0]["frames"] + rows[2]["frames"])
        self.assertEqual(selected[1]["start"], rows[0]["stop"])
        for extra in [dict(proxy=True), dict(integration="x"), dict(flags=[])]:
            with self.assertRaises(ValueError):
                subset(rows, [evidence[0], dict(evidence[1], **extra), evidence[2]])


if __name__ == "__main__":
    unittest.main()
