"""Validate marker source transfer and recovery against frozen inputs, no physics integration."""

from pathlib import Path
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from adapters import cases
from tools.dataset import validate_reviewers, validate
from placement_refine import origins, anchor, sites, projected
from marker_transfer import soften, gentle_seed, gentle
from sonic_transfer.source import model
from sonic_transfer.common import read, digest
from marker_transfer import validate_seed, build, transfer_base, offsets, avoid_desk

example = transfer_base / "cases/dojo_O03-7-transfer"


class TestMarker(unittest.TestCase):
    def test_distinct_source(self):
        validate_seed()
        self.assertEqual(next(cases(["dojo:O03-7-transfer"]))[1:], (build, (7,)))
        with self.assertRaises(ValueError):
            build(None, 2)

    def test_shift_sites(self):
        actual = np.array(read(example / "placement.json")["offsets"][1:])
        target = actual[0] - [0, 0.03]
        np.testing.assert_allclose(actual, offsets(target), rtol=0, atol=1e-14)
        self.assertEqual(len(np.unique(actual, axis=0)), 13)

    def test_hand_taper_and_rejoin(self):
        validate_seed(gentle_seed)
        with self.assertRaises(ValueError):
            gentle(None, 7)
        meta = read(example / "profile.json")
        with np.load(example / "input.npz") as z:
            h = z["hands"]
        k = 65 + meta["closure"]
        out = soften(h, meta["closure"], 30)
        np.testing.assert_array_equal(out[: k - 9], h[: k - 9])
        np.testing.assert_array_equal(out[k + 25 :], h[k + 25 :])
        np.testing.assert_array_equal(out[:, :7], h[:, :7])
        np.testing.assert_allclose(
            out[k + 5, 7:], 0.7 * h[k + 5, 7:] + 0.3 * h[k - 10, 7:], atol=1e-7
        )
        self.assertEqual(digest(out), read(gentle_seed / "profile.json")["hand_sha"])
        with self.assertRaises(ValueError):
            soften(h, meta["closure"], 110)

    def test_repeat_requires_same_motion(self):
        for key in origins:
            r = read(anchor(key) / "try00/result.json")
            d = projected(key)
            self.assertEqual(len(sites(key, d, r)), 13)
            for field in ("force_sha", "trace_sha", "token_sha", "initial_sha"):
                with self.assertRaises(ValueError):
                    sites(key, d, dict(r, **{field: "different"}))
            with self.assertRaises(ValueError):
                sites(key, d + 0.001, r)

    def test_marker_training_evidence(self):
        info = read(Path(__file__).resolve().parents[1] / "training.json")
        validate_reviewers(info)
        with self.assertRaises(ValueError):
            validate_reviewers(dict(info, checks={}))
        r = next(x for x in info["train"] if x["source_id"] == gentle_seed.name)
        r = dict(r, start=0, stop=r["frames"])
        validate([r], r["frames"])
        for key, bad in (
            ("integration", "wrong"),
            ("warnings", ["contact"]),
            ("last_25_other_contacts", 1),
            ("last_25_min_clearance_m", 0.029),
            ("final_opposition", False),
        ):
            with self.assertRaises(ValueError):
                validate([dict(r, marker=dict(r["marker"], **{key: bad}))], r["frames"])

    def test_exact_reset(self):
        from tools.review_marker import placement

        m = model(gentle_seed)
        q = np.array(read(gentle_seed / "profile.json")["initial"])
        self.assertTrue(placement(m, q, q, [0, 0])["original_local_xy"])
        i = m.joint("O11_free").qposadr[0]
        x = q.copy()
        x[i : i + 2] += [0.03, -0.04]
        out = placement(m, q, x, [0.03, -0.04])
        self.assertFalse(out["original_local_xy"])
        self.assertAlmostEqual(out["reset_distance_m"], 0.05)
        for j in (0, i + 2, i + 3):
            bad = x.copy()
            bad[j] += 1e-10
            with self.assertRaises(ValueError):
                placement(m, q, bad, [0.03, -0.04])

    def test_peak_time(self):
        from marker_transfer import heldout, measured_desk_impact

        p = heldout / "cases/dojo_O03-9-gentle"
        tick = measured_desk_impact(p)
        self.assertEqual(tick, 418)
        with np.load(p / "input.npz") as z:
            body = z["body"]
        b, _ = avoid_desk(model(p), body, tick - 65, 6)
        np.testing.assert_array_equal(b[tick + 27 :], body[tick + 27 :])
        np.testing.assert_array_equal(b[: tick - 27], body[: tick - 27])
        with self.assertRaises(ValueError):
            measured_desk_impact(heldout / "cases/dojo_O03-8-gentle")

    def test_pulse(self):
        m = model(example)
        k = read(example / "profile.json")["closure"]
        with np.load(example / "input.npz") as z:
            base = z["body"]
        b, d = avoid_desk(m, base, k, 12)
        np.testing.assert_array_equal(b[: k + 65 - 27], base[: k + 65 - 27])
        np.testing.assert_array_equal(b[k + 65 + 27 :], base[k + 65 + 27 :])
        np.testing.assert_array_equal(b[:, :29], base[:, :29])
        self.assertNotEqual(digest(b), digest(base))
        self.assertLess(d["right"]["peak_errors_m_rad_and_delta_rad"][0], 0.002)
        with self.assertRaises(ValueError):
            avoid_desk(m, base, k, 36)


if __name__ == "__main__":
    unittest.main()
