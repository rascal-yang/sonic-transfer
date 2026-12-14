"""Replay planning only. Read immutable H01 evidence, never advance simulation."""

from pathlib import Path
import unittest, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import ROOT, read
from sonic_transfer.source import model
from carton_approach import detect, correct, relief
from tools.carton_recovery import contact, assess

DAY = ROOT / "experiments/2026-12/14"
BASE = DAY / "20261214_0503_humano_replay"
MOD = DAY / "20261214_0509_humano_replay"


def case(ep):
    return BASE / "cases" / f"dojo_H01-{ep}-transfer"


def logs(ep):
    return [read(case(ep) / f"try{i:02}/result.json") for i in range(14)]


class TestApproach(unittest.TestCase):
    def test_only_repeated_hand_table(self):
        self.assertIsNone(detect(logs(43)))
        self.assertIsNone(detect(logs(45)))
        data = logs(23)
        with self.assertRaises(ValueError):
            detect(data[:-1])
        data[1]["first_touch"] = 100
        self.assertNotEqual(contact(data[1]), "approach/dining_table/hand")
        data[2]["peak_impacts"]["external"]["pairs"][0][0] = "right_wrist_roll_link"
        self.assertIsNone(detect(data))
        data[3]["status"] = "interrupted"
        with self.assertRaises(ValueError):
            detect(data)

    def test_reconstruct(self):
        for ep, side, col, window in [
            (23, "left", 22, [153, 198, 232, 277]),
            (49, "right", 29, [165, 210, 367, 412]),
        ]:
            signal = detect(logs(ep))
            self.assertEqual((signal["side"], signal["ramp"]), (side, window))
            p = case(ep)
            q = MOD / "cases" / f"dojo_H01-{ep}-avoid14"
            with np.load(p / "input.npz") as z, np.load(q / "input.npz") as new:
                ref = z["body"]
                b, pred = correct(model(p), ref, z["hands"], signal, 14)
                self.assertGreater(pred["min_dx_m"], 0)
                np.testing.assert_array_equal(b, new["body"])
                for key in ["hands", "initial"]:
                    np.testing.assert_array_equal(new[key], z[key])
                diff = np.where(ref != b)
                self.assertEqual(set(diff[1]), {col})
                self.assertEqual((min(diff[0]), max(diff[0])), (window[0] + 1, window[-1] - 1))

    def test_support_is_not_success(self):
        report = assess(case(45))
        self.assertIsNone(report["selected"])
        self.assertEqual(report["joint"], 12)
        self.assertEqual(report["review"]["terminal_carton_support"], 12)
        self.assertNotEqual(report["route"]["status"], "ready")

    def test_relief(self):
        p = case(45)
        for cm in [2, 4]:
            q = DAY / f"20261214_0512_humano_replay/cases/dojo_H01-45-relief{cm}"
            row = read(q / "profile.json")
            with np.load(p / "input.npz") as z, np.load(q / "input.npz") as new:
                b, a = relief(model(p), z["body"], z["hands"], row["wrist_relief"], cm)
                self.assertEqual(a, row["relief_ik"])
                np.testing.assert_array_equal(new["body"], b)
                np.testing.assert_array_equal(z["body"][:822], b[:822])
                np.testing.assert_array_equal(z["body"][:, 29:], b[:, 29:])
                np.testing.assert_array_equal(new["hands"], z["hands"])

    def test_resume(self):
        from unittest.mock import patch
        from tools.carton_recovery import next_branch

        for ep, selectors in [(23, ["avoid14"]), (45, ["relief2", "relief4"])]:
            p = case(ep)
            old = assess(p)["route"]
            self.assertEqual(old["status"], "already_audited")
            self.assertEqual(old["selectors"], [])
            with patch.object(Path, "glob", return_value=[]):
                preview = next_branch(
                    p, read(p / "profile.json"), logs(ep), dict(status="no_anchor")
                )
            if ep == 23:
                self.assertEqual(preview["selectors"], ["dojo:H01-23-avoid14"])
            self.assertEqual(sorted(old["reused"]), [f"dojo:H01-{ep}-{s}" for s in selectors])
        for ep in [35, 43, 46]:
            self.assertEqual(assess(case(ep))["route"]["status"], "no_anchor")

    def test_grasp_overlap(self):
        data = logs(23)
        data[1]["first_touch"] = 230
        self.assertIsNone(detect(data))


if __name__ == "__main__":
    unittest.main()
