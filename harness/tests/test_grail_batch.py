"""Offline checks for single-factor bottle recovery, transfer and hand-only support."""

import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sonic_transfer.common import BODY, read, digest
from sonic_transfer.source import model
from adapters import cases
from tools.review_bottle import review
from tools.dataset import validate, validate_reviewers
from grail_batch import HERE, build, SEED, MANIFEST, SOURCES
from grail_retry import FINE, WATER, previous, sweep, control, intervene


class BottleTransfer(unittest.TestCase):
    def test_elbow_only(self):
        with np.load(WATER / "input.npz") as src, np.load(SEED / "input.npz") as dst:
            for k in ("initial", "hands"):
                np.testing.assert_array_equal(src[k], dst[k])
            delta = dst["body"] - src["body"]
            i = BODY.index("right_elbow_joint") + 7
            self.assertFalse(np.delete(delta, i, axis=1).any())
            self.assertFalse(delta[65:].any())
            self.assertFalse(delta[:11].any())
            np.testing.assert_allclose(delta[34:46, i], -1.0)
            with tempfile.TemporaryDirectory() as tmp:
                _, q, b, h = build(Path(tmp), "bottled_water_1__000")
                for val, k in zip((q, b, h), ("initial", "body", "hands")):
                    np.testing.assert_array_equal(val, dst[k])

    def test_shoulder_scope(self):
        from tools.grail_shoulder import previous as base, build as roll

        for src in ("alcohol_7__005", "beer_6__002"):
            for amt in (24, 32):
                selector = f"grail:{src}-out{amt}"
                name, fn, args = next(cases([selector]))
                self.assertEqual((name, fn, args), (selector.replace(":", "_"), roll, (src, amt)))
                with tempfile.TemporaryDirectory() as tmp, np.load(base(src) / "input.npz") as z:
                    _, q, b, h = fn(Path(tmp), *args)
                    np.testing.assert_array_equal(q, z["initial"])
                    np.testing.assert_array_equal(h, z["hands"])
                    delta = b - z["body"]
                    j = 7 + BODY.index("right_shoulder_roll_joint")
                    self.assertFalse(np.delete(delta, j, axis=1).any())
                    self.assertFalse(delta[:25].any())
                    self.assertFalse(delta[82:].any())
                    np.testing.assert_allclose(delta[44:66, j], -amt * 0.01)
        with self.assertRaises(ValueError):
            list(cases(["grail:beer_6__002-out30"]))

    def test_timing(self):
        p = previous("alcohol_0__002")
        r = read(p / "profile.json")
        with np.load(p / "input.npz") as z:
            for width in (16, 20):
                t = r["closure"] + 65
                h = z["hands"]
                b = z["body"]
                intervene(b, h, dict(r, start_y=0.0, ramp_ticks=width))
                np.testing.assert_array_equal(b, z["body"])
                np.testing.assert_array_equal(h[:, :7], z["hands"][:, :7])
                np.testing.assert_allclose(h[t, 7:], h[-1, 7:] / 2)
                np.testing.assert_array_equal(h[t + width // 2 :], z["hands"][t + width // 2 :])
                np.testing.assert_array_equal(
                    h[: t - width // 2 + 1], z["hands"][: t - width // 2 + 1]
                )
                self.assertFalse(np.array_equal(h, z["hands"]))

    def test_placement(self):
        parent = previous("alcohol_0__002")
        self.assertEqual(sweep(parent)["sites"], read(FINE / "placement.json")["offsets"][1:])
        all_points = np.vstack(
            (
                read(parent / "placement.json")["offsets"],
                sweep(parent)["sites"],
                sweep(FINE)["sites"],
            )
        )
        self.assertEqual(len(np.unique(all_points.round(7), axis=0)), len(all_points))

    def test_manifest(self):
        data = read(MANIFEST)["cases"]
        self.assertEqual(list(data), SOURCES)
        self.assertEqual(len(set(v["raw_sha"] for v in data.values())), 12)
        for name, entry in data.items():
            self.assertEqual(entry["status"], "eligible")
            self.assertNotEqual(entry["raw_sha"], read(SEED / "profile.json")["raw_sha"])
            self.assertEqual(next(cases(["grail:" + name + "-prep"]))[1:], (build, (name,)))
        with self.assertRaises(ValueError):
            list(cases(["grail:bottled_water_1__000-prep"]))

    def test_admission(self):
        path = SEED / "try01"
        a = read(path / "replay.json")
        with np.load(path / "frames.npz") as z:
            x = z["qpos"]
        b = review(path, model(SEED), x, a)
        self.assertEqual(b["geometry_opposed_ticks"], 50)
        self.assertFalse(b["other_contacts"])
        y = x.copy()
        y[0, 0] += 0.01
        with self.assertRaises(ValueError):
            review(path, model(SEED), y, {**a, "trace_sha": digest(y)})
        with self.assertRaises(ValueError):
            review(path, model(SEED), x, {**a, "final_opposed": 39})
        info = read(HERE / "training.json")
        validate_reviewers(info)
        r = next(r for r in info["train"] if r["integration"] == a["integration_sha"])
        self.assertEqual(b, r["bottle"])
        for change in (
            dict(terminal_opposition=False),
            dict(force_opposed_ticks=39),
            dict(other_contacts=["table"]),
            dict(max_axis_error_rad=0.651),
            dict(integration="other"),
        ):
            bad = {**r, "bottle": {**b, **change}}
            with self.assertRaises(ValueError):
                validate([bad if item is r else item for item in info["train"]], info["frames"])


if __name__ == "__main__":
    unittest.main()
