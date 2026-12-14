"""Offline regressions. No mj_step and no mutation of frozen evidence."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sonic_transfer.audit import differences
from sonic_transfer.common import BASELINE, PRE, read
from sonic_transfer.encoding import encoder_observation
from sonic_transfer.evidence import load_accepted
from sonic_transfer.planning import clearance, close_hand, placements, tighten
from sonic_transfer.quality import assess
from sonic_transfer.source import model, prepare


class SourceTest(unittest.TestCase):
    def test_from_raw(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mujoco.mj_step", side_effect=AssertionError),
        ):
            for ep in (215, 216):
                with self.subTest(ep=ep):
                    case = BASELINE / "cases" / str(ep)
                    out = Path(tmp) / str(ep)
                    s = prepare(BASELINE / "inputs", ep, out)
                    self.assertEqual(
                        (case / "scene.xml").read_bytes(), (out / "scene.xml").read_bytes()
                    )
                    with np.load(case / "input.npz") as old, np.load(out / "input.npz") as new:
                        for k in old:
                            self.assertEqual(old[k].dtype, new[k].dtype)
                            np.testing.assert_array_equal(old[k], new[k])
                        fingers = tighten(close_hand(new["hands"], s["close"]), s["close"])
                        with np.load(case / "s1_G03/commands.npz") as accepted:
                            np.testing.assert_array_equal(fingers, accepted["hands"])
                        self.assertEqual(len(fingers), s["n"] + PRE + 150)

    def test_wrong_task(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "chips_can"):
                prepare(BASELINE / "inputs", 0, Path(temp) / "box")

    def test_quaternion_feedback(self):
        body = np.zeros((20, 36))
        body[:, 3] = 1
        first = encoder_observation(body, 0, [1, 0, 0, 0], np.arange(29))
        turned = encoder_observation(body, 0, [0, 0, 0, 1], np.arange(29))
        np.testing.assert_array_equal(first[:601], turned[:601])
        self.assertFalse(np.array_equal(first[601:661], turned[601:661]))
        with self.assertRaises(ValueError):
            encoder_observation(body, 0, [0, 0, 0, 0], np.arange(29))


class PlanningTest(unittest.TestCase):
    def test_only_left_roll(self):
        x = np.zeros((245, 36))
        y = clearance(x, 0.21)
        self.assertFalse(x.any())
        self.assertFalse(np.delete(y, 23, axis=1).any())
        self.assertFalse(y[:21, 23].any())
        self.assertTrue(np.all(y[100:, 23] == 0.21))

    def test_wrist_frame_transport(self):
        q = np.zeros(78)
        q[50:53] = [0.2, 0.1, 1.0]
        template = np.zeros((245, 10))
        template[:, 3] = 1
        moved = template.copy()
        moved[:, 3:7] = [0, 0, 0, 1]
        moved[:, 0] = 1.0
        pts = placements(q, q, 92, template, moved)
        np.testing.assert_allclose(pts[:4], [[0.8, -0.1], [0.2, 0.1], [0.81, -0.1], [0.8, -0.11]])
        with self.assertRaises(ValueError):
            placements(q, q, 92, template, moved[:10])


class VerificationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = BASELINE / "cases/215"
        cls.m = model(cls.case)
        with np.load(cls.case / "s1_G03/evidence.npz") as archive:
            cls.data = dict(archive)

    def setUp(self):
        self.a = read(self.case / "s1_G03/result.json")
        self.r = {k: v.copy() for k, v in self.data.items()}

    def test_accepted(self):
        for ep in (215, 216):
            self.assertFalse(differences(BASELINE / "cases" / str(ep)))
            sample = load_accepted(BASELINE, ep)
            self.assertNotIn("tokens", sample)
            self.assertLessEqual(sample["settling"]["slip_last_s_m"], 0.0075)

    def test_left_contact(self):
        self.r["other"][20, 0] = 1.0
        assess(self.m, self.a, self.r)
        self.assertFalse(self.a["accepted"])
        self.assertIn("left_target", self.a["flags"])

    def test_last_second_slip(self):
        self.r["qpos"][-1, 50] += 0.04
        assess(self.m, self.a, self.r)
        self.assertFalse(self.a["physical"])

    def test_unsupported_hold(self):
        self.r["forces"][-200:, :3] = 0
        assess(self.m, self.a, self.r)
        self.assertFalse(self.a["accepted"])

    def test_grip_peak(self):
        self.r["forces"][0, 1] = 51
        assess(self.m, self.a, self.r)
        self.assertFalse(self.a["quality"])

    def test_short_or_nan(self):
        self.r["qpos"] = self.r["qpos"][:-1]
        with self.assertRaises(ValueError):
            assess(self.m, self.a, self.r)
        self.r["qpos"] = self.data["qpos"].copy()
        self.r["qpos"][0, 3] = np.nan
        with self.assertRaises(ValueError):
            assess(self.m, self.a, self.r)

    def test_corrupted_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(BASELINE / "certified.json", folder / "certified.json")
            path = folder / "cases/215/s1_G03"
            shutil.copytree(self.case / "s1_G03", path)
            (path / "replay.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed evidence"):
                load_accepted(folder, 215)
