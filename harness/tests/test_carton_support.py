"""H01 continuation tests use archived states only."""

import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sonic_transfer.common import read
from sonic_transfer.source import model
from adapters import cases
from carton_support import source, stencil, unilateral, build, arm_reference, additional, evidence
from runner import publishable
from carton_transfer import transferred_sites


class Support(unittest.TestCase):
    def setUp(self):
        self.base = source(47)
        self.xys = read(self.base / "placement.json")["offsets"]
        self.trials = [read(self.base / f"try{i:02}/result.json") for i in range(14)]

    def test_support_not_accepted(self):
        self.assertEqual([i for i, v in enumerate(self.trials) if v["accepted"]], [9, 10, 12])
        self.assertFalse(any(map(publishable, self.trials)))
        self.assertEqual(stencil(self.xys, self.trials)["parent_index"], 10)
        with self.assertRaises(ValueError):
            stencil(self.xys, self.trials[:-1])
        for r in self.trials:
            r.pop("carton_support", None)
        with self.assertRaises(ValueError):
            stencil(self.xys, self.trials)

    def test_new_sites(self):
        s = evidence(47)
        self.assertEqual(s["side"], "left")
        sites = s["offsets"]
        self.assertEqual(len(set(map(tuple, sites))), 13)
        self.assertTrue(np.all(np.array(sites)[:, 1] < self.xys[10][1]))
        self.assertGreater(
            min(np.linalg.norm(np.asarray(sites) - v, axis=1).min() for v in self.xys), 0.009
        )
        row = dict(episode=47, support_search=s)
        center = np.asarray(self.xys[1]) + [0.03, 0.01]
        self.assertTrue(np.allclose(transferred_sites(center), self.xys[1:]))
        with self.assertRaises(ValueError):
            additional(row, {**self.trials[0], "token_sha": "wrong"}, center)

    def test_scope(self):
        r = read(self.base / "profile.json")
        with np.load(self.base / "input.npz") as z:
            body = z["body"]
        for phase, start in [("early", 624), ("late", 707)]:
            self.assertEqual(
                next(cases(["dojo:H01-47-arm" + phase]))[1:], (unilateral, (47, phase))
            )
            b, log = arm_reference(model(self.base), body, r, "left", phase)
            self.assertEqual(log["ramp"], [start, start + 55])
            self.assertTrue(np.array_equal(b[: start + 1], body[: start + 1]))
            self.assertTrue(np.array_equal(b[:, :22], body[:, :22]))
            self.assertTrue(np.array_equal(b[:, 29:], body[:, 29:]))
            self.assertFalse(np.array_equal(body, b))
        self.assertEqual(next(cases(["dojo:H01-47-support"]))[1:], (build, (47,)))

    def test_tilt_and_fine(self):
        from carton_support import tilt_path, phase_path, slope, bracket

        for phase in ("early", "late"):
            base = phase_path(47, phase)
            child = tilt_path(47, phase)
            self.assertEqual(slope(base)["sites"], read(child / "placement.json")["offsets"][1:])
            for k in (
                "trace_sha",
                "motor_sha",
                "integration_sha",
                "hand_sha",
                "token_sha",
                "force_sha",
            ):
                self.assertEqual(
                    read(child / "try00/result.json")[k], read(base / "try00/result.json")[k]
                )
        grid = bracket(child)
        self.assertEqual(len(set(map(tuple, grid["sites"]))), 13)
        _, i, j = grid["pairs"][0]
        self.assertEqual((i, j), (4, 3))
        coords = np.array(read(child / "placement.json")["offsets"])
        np.testing.assert_allclose(
            grid["sites"][0], (coords[i] + coords[j]) / 2, rtol=0, atol=1e-15
        )
        with self.assertRaises(ValueError):
            bracket(tilt_path(47, "early"))

    def test_anchors(self):
        from carton_support import tilt_path

        p = tilt_path(47, "late")
        for i in (3, 4):
            a = read(p / f"try{i:02}/result.json")
            self.assertTrue(a["accepted"])
            self.assertFalse(publishable(a))
        self.assertTrue(read(p / "try03/result.json")["carton_support"]["warnings"])
        self.assertTrue(read(p / "try04/result.json")["carton_review"]["warnings"])
        replay = read(tilt_path(47, "early") / "try08/replay.json")
        self.assertTrue(
            publishable(replay) and replay["certified"] and all(replay["matched"].values())
        )

    def test_case_lineage(self):
        from unittest.mock import patch
        from tools.continue_carton import plan
        from carton_support import tilt_path, phase_path, archive

        self.assertEqual(plan(self.base, "auto")["status"], "in_training")

        def initial(p):
            if p.name == "training.json":
                return {"train": []}
            return read(p)

        with patch("tools.continue_carton.read", side_effect=initial):
            for case, count in [
                (self.base, 2),
                (phase_path(47, "late"), 1),
                (tilt_path(47, "late"), 1),
            ]:
                decision = plan(case, "auto")
                self.assertEqual(decision["status"], "already_audited")
                self.assertEqual(len(decision["reused"]), count)
                self.assertFalse(decision["selectors"])
            self.assertEqual(
                plan(tilt_path(47, "early"), "auto")["status"], "certified_check_export"
            )
        with patch.dict("os.environ", {"H01_PARENTS": "{}"}):
            self.assertIsNone(archive("arm", "0329"))


if __name__ == "__main__":
    unittest.main()
