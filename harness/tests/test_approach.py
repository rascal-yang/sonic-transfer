"""Regenerate archived references and reject out-of-scope approach repairs."""

from pathlib import Path
import unittest
import numpy as np
from tools.faucet_approach import BASE, TUCK_BASE, adjusted, retract, parent, witness
from sonic_transfer.source import model


class Approach(unittest.TestCase):
    def test_isolated_witness(self):
        self.assertEqual(witness(parent(581)).parent.name, "try10")
        for ep in (574, 559, 585, 591):
            with self.assertRaisesRegex(ValueError, "isolated"):
                witness(parent(ep))

    def test_matched_arms(self):
        c = parent(581)
        m = model(c)
        with np.load(c / "input.npz") as z:
            for cm, root in [(4, TUCK_BASE), (6, BASE.with_name("20261214_0838_humano_replay"))]:
                body, _ = adjusted(m, z["body"], cm, 488)
                other = root / "cases" / f"simple_faucet-581-raise{cm}" / "input.npz"
                with np.load(other) as v:
                    np.testing.assert_array_equal(v["body"], body)
                    for k in ("hands", "initial"):
                        np.testing.assert_array_equal(v[k], z[k])
                frames, joints = np.where(body != z["body"])
                self.assertTrue(frames.min() > 19 and frames.max() < 229 and joints.min() >= 22)
            with self.assertRaises(ValueError):
                adjusted(m, z["body"], 4, 110)

    def test_tuck_prep_only(self):
        c = TUCK_BASE / "cases/simple_faucet-581-raise4"
        m = model(c)
        with np.load(c / "input.npz") as z:
            b = z["body"]
            v = retract(m, b, 0.20)
            frames, joints = np.where(v != b)
            self.assertEqual(set(joints), {22, 25, 29, 32})
            self.assertTrue(frames.min() > 10 and frames.max() < 65)
            self.assertAlmostEqual((v - b)[33, 22], 0.20)
            for j in (22, 29):
                np.testing.assert_allclose((v - b)[:, j], (b - v)[:, j + 3], atol=1e-15)
            with self.assertRaises(ValueError):
                retract(m, b, 0.6)

    def test_outward_only(self):
        from tools.faucet_approach import OUT_BASE, outward_roll

        c = OUT_BASE / "cases/simple_faucet-581-tuck28"
        m = model(c)
        with np.load(c / "input.npz") as z:
            b = z["body"]
            v = outward_roll(m, b, 0.22)
            frames, joints = np.where(v != b)
            self.assertEqual(set(joints), {30})
            self.assertTrue(frames.min() > 10 and frames.max() < 99)
            self.assertAlmostEqual((v - b)[50, 30], -0.22)
            with self.assertRaises(ValueError):
                outward_roll(m, b, 0.40)
