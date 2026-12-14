"""Offline regression against frozen Dojo inputs and the independent terminal evidence."""

from pathlib import Path
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sonic_transfer.common import digest, read, ROOT
from sonic_transfer.source import model
from dojo_lift import hands, hold, squeeze
from tools.lift_ik import advance, extend
from tools.carton_ik import narrow
from tools.review_marker import review
from gates import interaction


def case(t, name):
    return ROOT / f"experiments/2026-12/14/20261214_{t}_humano_replay/cases/dojo_{name}"


source = case("0027", "O03-2-h50")
previous = case("0041", "O03-2-rise7-hold55")
current = case("0046", "O03-2-rise7-hold55-axial")


class Lifts(unittest.TestCase):
    def test_hand_scope(self):
        cmd = np.arange(150 * 14, dtype="f").reshape(150, 14)
        measured = np.ones((50, 14))
        for code, first in (("O03", 7), ("H01", 0)):
            expected = cmd.copy()
            expected[65:-35, first:] = (expected[65:-35, first:] + 1) / 2
            np.testing.assert_array_equal(hands(code, cmd, measured), expected)
        with self.assertRaises(ValueError):
            hands("H04", cmd, measured)

    def test_finger_variants(self):
        with np.load(source / "input.npz") as z:
            cmd = z["hands"]
        latch = hold(cmd, 353, 55)
        np.testing.assert_array_equal(latch[:473], cmd[:473])
        np.testing.assert_array_equal(latch[:, :7], cmd[:, :7])
        self.assertTrue((latch[473:, 7:] == cmd[473, 7:]).all())
        self.assertEqual(digest(latch), read(current / "profile.json")["hand_sha"])
        for gain in [30, 60, 100, -30, -60, -100]:
            thumb = squeeze(cmd, 353, gain)
            np.testing.assert_array_equal(thumb[:449], cmd[:449])
            np.testing.assert_array_equal(np.delete(thumb, 8, 1), np.delete(cmd, 8, 1))
            np.testing.assert_allclose(
                thumb[464:, 8], cmd[464:, 8] + gain / 100 * (cmd[-1, 8] - cmd[464:, 8]), atol=1e-7
            )
        with self.assertRaises(ValueError):
            squeeze(cmd, 353, 90)
        with self.assertRaises(ValueError):
            hold(cmd, 353, 60)

    def test_wrist_scope(self):
        with np.load(source / "input.npz") as z:
            b = z["body"]
        raised, _ = advance(model(source), b, 353, 7)
        np.testing.assert_array_equal(raised[:451], b[:451])
        np.testing.assert_array_equal(raised[548:], b[548:])
        np.testing.assert_array_equal(raised[:, :29], b[:, :29])
        self.assertEqual(digest(raised), read(current / "profile.json")["body_sha"])
        carton = case("0040", "H01-14-h50")
        with np.load(carton / "input.npz") as z:
            out, diag = narrow(model(carton), z["body"], z["hands"], 2)
            np.testing.assert_array_equal(out[:, :22], z["body"][:, :22])
            np.testing.assert_array_equal(
                out[: diag["last_low"] - 57], z["body"][: diag["last_low"] - 57]
            )
            self.assertEqual(
                digest(out), read(case("0043", "H01-14-in2") / "profile.json")["body_sha"]
            )

    def test_placement_reconstruction(self):
        delta = np.array(read(previous / "placement.json")["offsets"][1])
        actual = read(current / "try00/result.json")
        new = extend(current, delta, actual)
        self.assertEqual(len(new), 13)
        np.testing.assert_array_equal(new[0], read(current / "try01/plan.json")["offset"])
        with self.assertRaises(ValueError):
            extend(current, delta, {**actual, "token_sha": "changed"})
        with self.assertRaises(ValueError):
            extend(current, delta + 0.001, actual)

    def test_terminal_window(self):
        m = model(current)
        p = current / "try01"
        with np.load(p / "frames.npz") as z:
            x = z["qpos"]
        proof = read(p / "replay.json")
        verified = review(m, x, proof)
        self.assertEqual(verified["last_25_opposition_geometry"], 25)
        self.assertEqual(verified["warnings"], [])
        self.assertEqual(verified["hold_intervals"][-1], [541, 588])
        with self.assertRaises(ValueError):
            review(m, x[:-1], proof)
        sides = np.zeros((588, 4, 6))
        sides[:65, :, 5] = 1
        sides[-25:, :, 2] = 1

        def evaluate():
            return interaction(
                m, dict(task="marker"), dict(first_touch=563, end_speed=0), x[1:], None, sides
            )

        self.assertTrue(evaluate())
        sides[-25, :, 2] = 0
        self.assertFalse(evaluate())
        sides[-25, :, 2] = 1
        sides[-1, :, 5] = 1
        self.assertFalse(evaluate())


if __name__ == "__main__":
    unittest.main()
