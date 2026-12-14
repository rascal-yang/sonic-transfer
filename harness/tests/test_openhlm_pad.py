"""Offline controls for the proxy-only pad selector and on-policy motion screen."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openhlm_pad import CASE, fidelity, correction, registered
from sonic_transfer.source import model
from sonic_transfer.common import read
from runner import publishable


class PadTest(unittest.TestCase):
    def test_baseline_fails_wrist_but_not_physical(self):
        with np.load(CASE / "reference.npz") as ref, np.load(CASE / "try00/frames.npz") as z:
            screen = fidelity(model(CASE), ref, z["qpos"])
        self.assertFalse(screen["training_allowed"])
        self.assertEqual(screen["violations"], ["wrist_m.right.p95"])
        self.assertIn("hand_rad.unavailable", screen["flags"])
        self.assertIn("review_only", screen["flags"])
        a = read(CASE / "try00/result.json")
        self.assertTrue(publishable(a))
        self.assertFalse(publishable(dict(a, pad_fidelity=screen)))
        clean = dict(screen, violations=[], flags=screen["flags"][:2])
        self.assertTrue(publishable(dict(a, pad_fidelity=clean)))
        self.assertFalse(publishable(dict(a, pad_fidelity=clean, accepted=False)))

    def test_withdrawal_scope(self):
        from openhlm_retreat import retreat, PARENT

        row = read(PARENT / "profile.json")
        j = row["release"] + 65
        with np.load(PARENT / "input.npz") as z:
            b = z["body"]
            new, log = retreat(model(PARENT), row, b, 18)
        self.assertEqual(list(log), ["right"])
        np.testing.assert_array_equal(b[: j + 5], new[: j + 5])
        np.testing.assert_array_equal(b[j + 98 :], new[j + 98 :])
        np.testing.assert_array_equal(b[:, :-7], new[:, :-7])
        self.assertGreater(np.linalg.norm(b - new), 0.0)

    def test_export_pair(self):
        from openhlm_return import ROOT, PARENT
        from sonic_transfer.common import sha

        folder = ROOT.parent / "20261214_0607_humano_replay"
        baseline = read(PARENT / "try00/result.json")
        self.assertTrue(baseline["physical"])
        self.assertFalse(baseline["quality"])
        for cm in [30, 34]:
            c = folder / "cases" / f"openhlm_redcan-32-edge{cm}"
            for k in ["scene.xml", "reference.npz", "input.npz"]:
                self.assertEqual(sha(c / k), sha(PARENT / k))
            a = read(c / "try00/replay.json")
            self.assertTrue(a["matched"]["pad_fidelity"] and a["certified"] and a["exact"])
            self.assertEqual(a["pad_fidelity"]["flags"], ["review_only", "hand_rad.unavailable"])
            self.assertEqual(a["redcan"]["release_check"]["late_right_ticks"], 0)
            self.assertEqual(a["environmental"], {})
            with np.load(c / "reference.npz") as ref, np.load(c / "try00/frames.npz") as z:
                self.assertEqual(a["pad_fidelity"], fidelity(model(c), ref, z["qpos"]))

    def test_planar_factor(self):
        row = read(CASE / "profile.json")
        with np.load(registered / "input.npz") as inputs, np.load(CASE / "input.npz") as ref:
            args = (model(CASE), inputs["body"], inputs["hands"], row, 1.0)
            full, before = correction(*args)
            new, after = correction(*args, xy_gain=0.85)
            np.testing.assert_array_equal(full, ref["body"])
            np.testing.assert_array_equal(after["rotation"], before["rotation"])
            np.testing.assert_allclose(after["delta"], before["delta"] * [0.85, 0.85, 1])
            i, j = before["window"]
            np.testing.assert_array_equal(new[:, :-7], full[:, :-7])
            np.testing.assert_array_equal(new[:i], full[:i])
            np.testing.assert_array_equal(new[j + 1 :], full[j + 1 :])
            self.assertNotEqual(new.tobytes(), full.tobytes())


if __name__ == "__main__":
    unittest.main()
