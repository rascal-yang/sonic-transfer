"""Offline regression tests of source pairing, task evidence, and training isolation."""

from pathlib import Path
import sys, unittest
import numpy as np

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from cycle_approach import correction, original
from cycle_balance import stabilize
from cycle_fixture import configured, origin
from lid_cycle import sites, review, HINGE
from sonic_transfer.common import read, digest
from sonic_transfer.source import model
from tools.dataset import validate
from runner import publishable


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = origin("sonic").parents[2] / "20261214_0217_humano_replay"
        cls.case = cls.folder / "cases/loco_sonic-stable"
        cls.m = model(cls.case)
        cls.path = cls.case / "try07"
        cls.a = read(cls.path / "replay.json")

    def test_approach(self):
        for lane in ["heft", "sonic"]:
            prev = original(lane)
            with np.load(prev / "input.npz") as z, np.load(origin(lane) / "input.npz") as y:
                ref = z["body"]
                target, log = correction(model(prev), ref, lane, 6)
                start = read(prev / "try00/result.json")["first_touch"]
                np.testing.assert_array_equal(target, y["body"])
                np.testing.assert_array_equal(target[start - 5 :], ref[start - 5 :])
                np.testing.assert_array_equal(target[:, :29], ref[:, :29])
                np.testing.assert_array_equal(z["hands"], y["hands"])

    def test_leg_scope(self):
        with np.load(origin("heft") / "input.npz") as z:
            b = z["body"]
            for pct in [50, 100]:
                x, plan = stabilize(b, pct)
                changed = np.argwhere(x != b)
                self.assertTrue(np.all((changed[:, 1] >= 7) & (changed[:, 1] < 19)))
                self.assertEqual(changed[:, 0].min(), 1361)
                self.assertEqual(changed[:, 0].max(), 1527)

    def test_native_fixture(self):
        for lane in ["heft", "sonic"]:
            current = self.folder / "cases" / f"loco_{lane}-stable"
            self.assertEqual(
                (current / "scene.xml").read_bytes(), configured(origin(lane) / "scene.xml")
            )
            for k in ("input.npz", "reference.npz"):
                with np.load(current / k) as x, np.load(origin(lane) / k) as y:
                    for name in x.files:
                        np.testing.assert_array_equal(x[name], y[name])
        j = self.m.joint(HINGE)
        self.assertEqual(self.m.dof_damping[j.dofadr[0]], 0.5)
        self.assertEqual(self.m.dof_frictionloss[j.dofadr[0]], 0.6)
        np.testing.assert_allclose(j.range, [-1.51844, -0.303688])

    def test_contact_window(self):
        m = self.m
        j = m.joint(HINGE).qposadr[0]
        x = np.zeros((50, m.nq))
        x[:, j] = (
            -1.51844 * np.r_[np.ones(9), 0.7, np.full(12, 0.19), np.full(9, 0.5), np.full(19, 0.85)]
        )
        f = np.zeros((200, 5))
        f[7 * 4 + 2, 0] = f[23 * 4 + 3, 0] = 1

        def flags():
            return review(m, x, f, dict(closed_at=10))["warnings"]

        self.assertEqual(flags(), [])
        f[7 * 4 + 2, 0] = 0
        self.assertIn("missing_closing_contact", flags())
        f[23 * 4 + 3, 0] = 0
        f[32 * 4, 0] = 2
        self.assertIn("missing_opening_contact", flags())
        x[-1, j] = -1.51844
        self.assertIn("unstable_end", flags())
        self.assertFalse(publishable(dict(accepted=True, cycle_review=dict(warnings=flags()))))

    def test_unreached_threshold_is_not_a_contact_diagnosis(self):
        m = self.m
        x = np.zeros((40, m.nq))
        j = m.joint(HINGE).qposadr[0]
        x[:, j] = -1.51844 * np.r_[np.ones(10), np.full(10, 0.19), np.full(20, 0.67)]
        f = np.ones((160, 5))
        result = review(m, x, f, dict(closed_at=10))
        self.assertIn("opening_threshold_not_reached", result["warnings"])
        self.assertNotIn("missing_opening_contact", result["warnings"])
        self.assertFalse(publishable(dict(accepted=True, cycle_review=result)))

    def test_certificate(self):
        a = self.a
        self.assertTrue(a["exact"] and a["certified"] and all(a["matched"].values()))
        self.assertEqual([a[k] for k in ("copied", "mixed", "same_float32_bytes")], [0, 0, 0])
        with np.load(self.path / "frames.npz") as z:
            self.assertEqual(a["trace_sha"], digest(z["qpos"]))
            f = -z["qpos"][1:, self.m.joint(HINGE).qposadr[0]] / 1.51844
        t = a["closed_at"]
        self.assertTrue(t >= 0 and (f[t : t + 5] <= 0.2).all() and min(f[-15:]) >= 0.8)
        self.assertEqual(len(set(map(tuple, sites()))), 13)
        self.assertEqual(read(self.case / "placement.json")["offsets"][1:], sites())

    def test_training_boundary(self):
        idx = read(here / "training.json")
        validate(idx["train"], idx["frames"])
        excluded = {
            r["experiment_id"] for r in idx["excluded"] if "cycle_hinge_runtime" in r["flags"]
        }
        self.assertTrue({origin(lane).parents[1].name for lane in ["sonic", "almi"]} <= excluded)
        (row,) = [r for r in idx["train"] if r["path"] == str(self.path)]
        for patch in [
            dict(frictionloss=0.1),
            dict(damping=0.1),
            dict(review=None),
            dict(min_tail=0.7999),
            dict(closed_at=-1),
            dict(review=dict(row["cycle"]["review"], first_reopened_80=None)),
            dict(review=dict(row["cycle"]["review"], contact_reopening=0)),
            dict(review=dict(row["cycle"]["review"], tail_span=0.051)),
        ]:
            bad = dict(row, start=0, stop=row["frames"], cycle={**row["cycle"], **patch})
            with self.assertRaises(ValueError):
                validate([bad], bad["frames"])


if __name__ == "__main__":
    unittest.main()
