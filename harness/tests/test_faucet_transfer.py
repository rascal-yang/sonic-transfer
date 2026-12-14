"""Check the source window, 581 regeneration and the exact scope of a hand-only change."""

import json, unittest, tempfile
from pathlib import Path
import numpy as np
from tools import faucet_transfer as transfer, faucet_hand as hand, expand
from sonic_transfer.common import read, sha


class FaucetTransfer(unittest.TestCase):
    def test_ranked_source_and_dedup(self):
        data = read(transfer.INDEX)
        cohort = transfer.validate(data)
        rows = [r for r in cohort["rows"] if r["status"] == "eligible"]
        self.assertTrue(all(r["cue"] > 259 for r in rows))
        self.assertEqual([r["episode"] for r in rows[20:24]], [552, 625, 627, 623])
        data["cohorts"][transfer.CODE]["rows"][0]["cue"] += 1
        with self.assertRaisesRegex(ValueError, "ranking drift"):
            transfer.validate(data)
        entries = expand.catalogue([transfer.CODE, "simple:balanced", "simple:faucet"])
        batches = expand.plan(entries, {}, 100)
        seen = [r["raw_sha"] for batch in batches.values() for r in batch["selected"]]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), len(entries["simple:faucet"]))

    def test_certified_seed(self):
        with tempfile.TemporaryDirectory() as tmp, np.load(transfer.SEED / "input.npz") as z:
            p = Path(tmp)
            r, q, b, h = transfer.build(p, 581)
            for k, v in (("initial", q), ("body", b), ("hands", h)):
                np.testing.assert_array_equal(z[k], v)
            for k in ("scene.xml", "reference.npz", "ik.json"):
                self.assertEqual(sha(p / k), sha(transfer.SEED / k))
            self.assertEqual(
                r["approach_dls"], read(transfer.SEED / "profile.json")["approach_dls"]
            )

    def test_hand_pair(self):
        run = "20261214_0859"
        c = hand.parent(591, run)
        with tempfile.TemporaryDirectory() as tmp, np.load(c / "input.npz") as z:
            p = Path(tmp)
            r, q, b, h = hand.build(p, 591, run, 0.25)
            self.assertEqual(r["right_hand_mix"], 0.25)
            np.testing.assert_array_equal(z["initial"], q)
            np.testing.assert_array_equal(z["body"], b)
            np.testing.assert_array_equal(z["hands"][:, :7], h[:, :7])
            np.testing.assert_array_equal(z["hands"][:65], h[:65])
            self.assertFalse(np.array_equal(z["hands"][65:, 7:], h[65:, 7:]))
            self.assertTrue(np.all(h[-36:] == h[-1]))
            with self.assertRaises(ValueError):
                hand.commands(c, 0.7)
            with self.assertRaises(ValueError):
                hand.parent(591, "../../invalid")

    def test_weight_compatibility(self):
        measured = np.ones((100, 14))
        h = np.zeros((200, 14))
        limits = np.tile([-0.45, 0.45], (7, 1))
        out = hand.blend(h, measured, limits)
        np.testing.assert_array_equal(out[65:, 7:], np.full((135, 7), 0.45))
        out = hand.blend(h, measured, limits, 0.25)
        np.testing.assert_array_equal(out[65:, 7:], np.full((135, 7), 0.25))
