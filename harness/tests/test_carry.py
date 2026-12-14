"""Offline regression for controlled carry, frozen releases, and proxy diagnostics."""

import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from bag import carry_reference, carry_projection, parent_case, treatment, tilt_summary
from sonic_transfer.common import read, BODY, ROOT, digest
from sonic_transfer.source import model
from tools.review_carry import evaluate, intervals, review

here = Path(__file__).resolve().parents[1]
parent = parent_case(treatment("hang40"))
shifted = parent_case(treatment("settle45"))


class CarryTests(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(parent.parents[1].name, "20261213_2346_humano_replay")
        self.assertEqual(shifted.parents[1].name, "20261214_0125_humano_replay")
        for key in ("../cases/a", "20261214_a/../../injected", "bad", "20261214_a/cases/.."):
            with self.assertRaises(ValueError):
                parent_case(dict(parent=key))

    def test_rejoin(self):
        with np.load(parent / "input.npz") as z:
            base = z["body"]
        m = model(parent)
        target = carry_reference(m, base, 0.55)
        np.testing.assert_array_equal(target[:615], base[:615])
        np.testing.assert_array_equal(target[1130:], base[1130:])
        idx = [BODY.index("left_elbow_joint") + 7, BODY.index("left_wrist_roll_joint") + 7]
        np.testing.assert_array_equal(np.flatnonzero((target != base).any(axis=0)), idx)
        np.testing.assert_allclose(target[850, idx] - base[850, idx], [0.1375, 0.4125])
        self.assertEqual(read(shifted / "profile.json")["body_sha"], digest(target))
        with self.assertRaises(ValueError):
            carry_reference(m, base, 0.75)

    def test_tilt(self):
        m = model(parent)
        with np.load(parent / "try11/frames.npz") as z:
            x = z["qpos"]
        a = tilt_summary(m, read(parent / "profile.json"), x)
        self.assertEqual(a["below_horizontal_intervals"], [[730, 1078]])
        projection = carry_projection(m, parent, 0.4)
        self.assertEqual(projection["predicted_inverted_ticks"], 0)
        actual = (
            ROOT
            / "experiments/2026-12/14/20261214_0124_humano_replay/cases/bag_hang40/try11/replay.json"
        )
        self.assertEqual(read(actual)["grip_review"]["tilt"]["below_horizontal_frames"], 92)

    def test_contact_gaps(self):
        n = 130
        t = np.arange(n)
        contact = (t >= 25) & (t <= 95)
        zero = np.zeros(n, dtype=bool)
        row = dict(lane="trash", events=dict(close=18, release=95), bin_height=0.36, bin_xy=[1, 0])
        obj = np.zeros((n, 3))
        obj[25:, 2] = 0.7
        obj[54:, 0] = 1
        axis = np.tile([0.0, 0.0, 1.0], (n, 1))
        a = evaluate(row, obj, contact, contact, zero, zero, axis)
        self.assertFalse(a["warnings"])
        self.assertFalse(a["training_allowed"])
        self.assertEqual(a["opposed_over_bin_final_20"], 20)
        contact[85:89] = False
        axis[35:48, 2] = -1
        a = evaluate(row, obj, contact, contact, zero, zero, axis)
        self.assertIn("inverted_bag", a["warnings"])
        self.assertIn("intermittent_opposition", a["warnings"])
        self.assertEqual(a["carry_discontinuities"], [[85, 89]])
        self.assertEqual(a["opposed_over_bin_final_20"], 16)
        self.assertEqual(intervals([True, False, True, True]), [[0, 1], [2, 4]])
        with self.assertRaises(ValueError):
            evaluate(row, obj, zero, zero, zero, zero, axis)

    def test_check_both_sources(self):
        index = read(here / "review_catalog.json")
        seen = set()
        for r in index["new"]:
            if r["task"] != "bin":
                continue
            pq = (
                Path(r["root"]) / r["dataset"] / f"data/chunk-000/episode_{r['episode']:06}.parquet"
            )
            a = review(Path(r["path"]), pq)
            self.assertEqual(a["integration"], r["integration"])
            self.assertFalse(a["training_allowed"])
            seen.add(r["source_lane"])
            if r["source_lane"] == "hiw_stereo":
                self.assertEqual(a["release"], 718)
                self.assertEqual(a["last_opposed"], 716)
                self.assertEqual(a["incidental"]["left_hip_roll_link"]["ticks"], 7)
            else:
                self.assertEqual(a["opposed_over_bin_final_20"], 20)
            self.assertEqual(a["reset_delta_xy_m"], r["offset"])
        self.assertEqual(seen, {"hiw_stereo", "trash"})


if __name__ == "__main__":
    unittest.main()
