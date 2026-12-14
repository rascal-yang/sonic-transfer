"""Offline predicates, replay provenance and selection regressions for the SIMPLE lever."""

from pathlib import Path
import sys, unittest, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters import cases, HERE
import numpy as np
from simple_turn import SIDE, quality, model, read, project
from tools.review_faucet import review
from tools.dataset import validate, validate_reviewers
from tools.training import select


class Turn(unittest.TestCase):
    def test_actuation(self):
        angle = np.zeros(125)
        angle[80:] = 0.8
        v = np.zeros_like(angle)
        hand = np.zeros(125, bool)
        hand[70:86] = 1
        for sign in [1, -1]:
            self.assertTrue(quality(angle * sign, v, hand)["passed"])
        for bad in [
            np.zeros_like(hand),
            np.roll(hand, 15),
            np.roll(hand, -10),
            np.arange(125) == 79,
        ]:
            self.assertFalse(quality(angle, v, bad)["passed"])
        for k, value in [(68, 0.04), (-14, 0.7), (-1, 0.12)]:
            a = angle.copy()
            a[k] = value
            self.assertFalse(quality(a, v, hand)["passed"])
        v[-14] = 0.26
        self.assertFalse(quality(angle, v, hand)["passed"])

    def test_right_arm_only(self):
        for ep in [539, 540]:
            c = SIDE / "cases" / f"simple_faucet-{ep}-side"
            name, fn, args = next(cases([f"simple:faucet-{ep}-sweep16"]))
            with tempfile.TemporaryDirectory() as td, np.load(c / "input.npz") as old:
                r, q, b, h = fn(Path(td), *args)
                np.testing.assert_array_equal(q, old["initial"])
                np.testing.assert_array_equal(h, old["hands"])
                np.testing.assert_array_equal(b[:, :29], old["body"][:, :29])
                t = 65 + r["closure"]
                np.testing.assert_array_equal(b[: t + 1], old["body"][: t + 1])
                self.assertGreater(abs(b - old["body"]).max(), 0.1)
                a = read(c / "profile.json")
                self.assertEqual(r["contact_bias"], a["contact_bias"])
                x = np.ones((r.get("ticks", len(h)) + 1, 2, 4, 3))
                np.testing.assert_allclose(
                    project(r, x), np.array(r["tip"][:2]) - 1 + a["contact_bias"]
                )
                with np.load(Path(td) / "reference.npz") as ref, np.load(c / "reference.npz") as p:
                    for k in p.files:
                        np.testing.assert_array_equal(ref[k], p[k])
        with self.assertRaises(ValueError):
            list(cases(["simple:faucet-540-sweep20"]))

    def test_training(self):
        info = read(HERE / "training.json")
        validate_reviewers(info)
        a = next(i for i in info["train"] if i["source_id"] == "simple_faucet-539-sweep16")
        other = next(i for i in info["excluded"] if i["source_id"] == "simple_faucet-539-sweep12")
        self.assertEqual(other["reason"], "duplicate")
        # select consumes unindexed reviews, before adding offsets and exclusion reasons.
        other = {k: v for k, v in other.items() if k != "reason"}
        candidate = {k: v for k, v in a.items() if k not in ("start", "stop")}
        self.assertEqual(select([other, candidate])["train"][0]["integration"], a["integration"])
        self.assertEqual(
            select([other, dict(candidate, flags=["lever_geometry"])])["train"][0]["integration"],
            other["integration"],
        )
        for change in (
            dict(integration="bad"),
            dict(min_abs_tail_rad=0.70),
            dict(other_robot_links=["right_wrist_yaw_link"]),
            dict(turn_with_hand_rad=0.31),
            dict(right_contacts={}),
            dict(lever=dict(a["faucet"]["lever"], first=45)),
        ):
            with self.assertRaises(ValueError):
                validate(
                    [
                        dict(i, faucet=dict(a["faucet"], **change)) if i is a else i
                        for i in info["train"]
                    ],
                    info["frames"],
                )

    def test_reaudit(self):
        p = SIDE.parent / "20261214_0404_humano_replay/cases/simple_faucet-539-sweep16/try02"
        a = read(p / "replay.json")
        with np.load(p / "frames.npz") as data:
            x = data["qpos"]
        m = model(p.parent)
        r = review(p, m, x, a)
        self.assertEqual(r["warnings"], [])
        self.assertTrue(r["palm_ticks"] > 0 and r["first_native"] < r["source_stop"])
        self.assertGreater(r["turn_with_hand_rad"], 0.7)
        with self.assertRaises(ValueError):
            review(p, m, x, dict(a, matched={"lever": False}))
        x[-1, -2] = 0
        with self.assertRaises(ValueError):
            review(p, m, x, a)


if __name__ == "__main__":
    unittest.main()
