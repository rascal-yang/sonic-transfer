"""Physical controls and source-relative proxy checks. No simulation steps."""

import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deposit import arc, adjust, template, check_motion, CASE
from hiw_pitch import CASE as HIW, adjust as relieve
from sonic_transfer.common import read, sha
from sonic_transfer.source import model
from runner import publishable


class Clearance(unittest.TestCase):
    def test_paired_arc_and_proof(self):
        original = template()
        self.assertEqual(original["flags"], ["deposit.tangent_m"])
        self.assertFalse(publishable(dict(accepted=True, support_audit=original)))
        batch = CASE.parents[1].with_name("20261214_0621_humano_replay")
        for name, selected in (("arc12", "try00"), ("arc22", "try11")):
            c = batch / "cases" / ("openhlm_redcan-32-" + name)
            p = c / selected
            row = read(c / "profile.json")
            proof = read(p / "replay.json")
            self.assertTrue(proof["certified"] and proof["matched"]["support_audit"])
            self.assertTrue(row["proxy"] and not proof["pad_fidelity"]["training_allowed"])
            self.assertEqual(sha(c / "reference.npz"), sha(CASE / "reference.npz"))
            m = model(c)
            with (
                np.load(CASE / "input.npz") as old,
                np.load(c / "input.npz") as new,
                np.load(p / "frames.npz") as z,
            ):
                b, log = adjust(m, old["body"], row, original)
                np.testing.assert_array_equal(new["body"], b)
                np.testing.assert_array_equal(old["hands"], new["hands"])
                np.testing.assert_array_equal(old["body"][:, :-7], b[:, :-7])
                np.testing.assert_array_equal(
                    old["body"][row["release"] + 65 :], b[row["release"] + 65 :]
                )
                self.assertLess(log["right"]["knots"][-2][0], row["release"] + 65)
                audit = check_motion(m, row, z["qpos"])
                self.assertEqual(audit, proof["support_audit"])
                self.assertFalse(audit["flags"])
                self.assertGreater(
                    audit["contact"]["deposit"]["first"], original["contact"]["deposit"]["first"]
                )
        direct = read(c / "try00/result.json")
        self.assertTrue(direct["physical"] and not direct["support_audit"]["flags"])
        self.assertFalse(publishable(direct))
        self.assertIn("external_peak", direct["flags"])

    def test_timing(self):
        self.assertEqual(arc(800, 300, 480, 12)[2], (300, 0.012))
        for x in [(30, 120, 12), (300, 320, 20), (300, 460, 0), (300, 840, 10)]:
            with self.assertRaises(ValueError):
                arc(800, *x)

    def test_idle_factor(self):
        with np.load(HIW / "input.npz") as a, np.load(HIW / "reference.npz") as ref:
            for mode in ["pitch", "arm"]:
                row = dict(read(HIW / "profile.json"), idle_scope=mode, pitch_relief=0.25)
                x = a["body"]
                b = relieve(x, ref["pose"], row)
                np.testing.assert_array_equal(b[:, :-7], x[:, :-7])
                np.testing.assert_array_equal(b[:56], x[:56])
                np.testing.assert_array_equal(b[415:], x[415:])
                cols = np.where(np.any(x != b, axis=0))[0]
                np.testing.assert_array_equal(
                    cols, [34] if mode == "pitch" else list(range(29, 36))
                )


if __name__ == "__main__":
    unittest.main()
