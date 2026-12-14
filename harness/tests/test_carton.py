"""Offline checks of H01 interventions and both training barriers."""

from pathlib import Path
import sys, unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carton_transfer import turn, original, offsets
from carton_review import audit, terminal
from sonic_transfer.common import read, ROOT, digest
from sonic_transfer.source import model
from tools.dataset import validate
from placement_refine import projected, sites, anchor
from runner import publishable


class Carton(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = (
            ROOT
            / "experiments/2026-12/14/20261214_0143_humano_replay/cases/dojo_H01-7-yaw35-lateral"
        )
        cls.attempt = cls.case / "try01"
        cls.replay = read(cls.attempt / "replay.json")
        cls.m = model(cls.case)
        with np.load(cls.attempt / "frames.npz") as f:
            cls.x = f["qpos"]

    def test_reference(self):
        with np.load(original / "input.npz") as z, np.load(self.case / "input.npz") as ready:
            b = z["body"]
            q, a = turn(self.m, b, z["hands"], 35)
            np.testing.assert_array_equal(q, ready["body"])
            np.testing.assert_array_equal(z["hands"], ready["hands"])
            np.testing.assert_array_equal(b[:331], q[:331])
            self.assertEqual(np.flatnonzero(np.any(b != q, 0)).tolist(), [28, 35])
            np.testing.assert_allclose(q[-1, [28, 35]] - b[-1, [28, 35]], [-0.35, 0.35])
            with self.assertRaises(ValueError):
                turn(self.m, b, z["hands"], 99)

    def test_projection(self):
        key = "H01-7-yaw35-lateral"
        c = projected(key)
        self.assertEqual(len(offsets(c)), 13)
        direct = read(anchor(key) / "try00/result.json")
        xy = sites(key, c, direct)
        np.testing.assert_allclose(np.array(xy[0]) - c, [-0.03, -0.01])
        np.testing.assert_array_equal(xy[0], read(self.attempt / "plan.json")["offset"])
        for delta, row in [(c + 0.01, direct), (c, dict(direct, token_sha="bad"))]:
            with self.assertRaises(ValueError):
                sites(key, delta, row)

    def test_tilt_and_clearance(self):
        self.assertEqual(digest(self.x), self.replay["trace_sha"])
        self.assertEqual(audit(self.m, self.x), self.replay["carton_review"])
        support = terminal(self.m, self.x, self.replay)
        self.assertEqual(support["bilateral_ticks"], 50)
        self.assertEqual(support["other_ticks"], 0)
        self.assertEqual(support["warnings"], [])
        self.assertTrue(publishable(self.replay))
        j = self.m.joint("H_carton_free").qposadr[0]
        bad = self.x.copy()
        bad[350, j + 3 : j + 7] = [0, 1, 0, 0]
        result = audit(self.m, bad)
        self.assertEqual(result["over45_count"], 1)
        self.assertFalse(publishable(dict(self.replay, carton_review=result)))
        bad = self.x.copy()
        bad[-1, j] += 1.0
        self.assertTrue(terminal(self.m, bad, self.replay)["warnings"])

    def test_tilt_filter_excludes_historical_success(self):
        case = anchor("H01-7-yaw35-lateral")
        old = read(case / "try01/result.json")
        self.assertTrue(old["accepted"])
        self.assertFalse(publishable(old))

    def test_resume_only_untried_sites(self):
        from carton_transfer import prior_case, remaining

        direct = read(prior_case / "try00/result.json")
        planned = read(prior_case / "placement.json")["offsets"][1:]
        self.assertEqual(len(remaining(direct, planned)), 11)
        self.assertEqual(remaining(direct, planned), planned[2:])
        with self.assertRaises(ValueError):
            remaining(direct, planned[::-1])

    def test_support_contact_rejection(self):
        from carton_transfer import prior_case

        p = prior_case / "try02"
        a = read(p / "replay.json")
        with np.load(p / "frames.npz") as z:
            support = terminal(model(prior_case), z["qpos"], a)
        self.assertTrue(a["certified"])
        self.assertEqual(support["other_ticks"], 50)
        self.assertFalse(publishable(dict(a, carton_support=support)))

    def test_secondary_targets(self):
        from carton_transfer import prior_case
        from carton_elbow import reach, adjust

        m = model(prior_case)
        with np.load(prior_case / "input.npz") as z:
            b = z["body"]
        for kind, v in (("reach", reach(m, b)[0]), ("elbow", adjust(m, b, 517, 2)[0])):
            np.testing.assert_array_equal(v[:543], b[:543], err_msg=kind)
            np.testing.assert_array_equal(v[:, :22], b[:, :22], err_msg=kind)
            self.assertFalse(np.array_equal(v[597:], b[597:]))

    def test_transfer_to_different_clock(self):
        from carton_transfer import transfer, prior_case
        import tempfile

        with tempfile.TemporaryDirectory() as t, np.load(prior_case / "input.npz") as p:
            row, q, b, h = transfer(Path(t), 3)
            self.assertEqual(row["orientation_plan"]["ramp"], [459, 499])
            for a, k in [(q, "initial"), (b, "body"), (h, "hands")]:
                np.testing.assert_array_equal(a, p[k])

    def test_manifest(self):
        data = read(Path(__file__).resolve().parents[1] / "training.json")
        row = next(r for r in data["train"] if r["path"] == str(self.attempt))
        row = dict(row, start=0, stop=row["frames"])
        validate([row], row["frames"])
        saved = row["carton"]
        for c in (
            None,
            dict(saved, peak_deg=46),
            dict(saved, support={}),
            dict(saved, integration="bad"),
        ):
            with self.assertRaises(ValueError):
                validate([dict(row, carton=c)], row["frames"])


if __name__ == "__main__":
    unittest.main()
