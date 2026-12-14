"""Check exclusive variant replacement and replay data. No simulator steps."""

import unittest
import numpy as np
from tools.choose_variants import choose, eligible
from tools.washer_refine import adjusted, baseline, metrics
from sonic_transfer.common import read, ROOT, digest
from sonic_transfer.source import model


class VariantChoice(unittest.TestCase):
    def setUp(self):
        self.inc = dict(
            task="washer",
            source="Dojo",
            source_sha256="a",
            integration="a1",
            source_id="old",
            frames=5,
            start=0,
            stop=5,
            flags=[],
        )
        self.alt = dict(
            task="washer",
            source="Dojo",
            source_sha256="a",
            integration="a2",
            source_id="new",
            frames=8,
            reason="duplicate",
            flags=[],
        )
        self.src = dict(
            train=[self.inc, dict(self.inc, source_sha256="b", integration="b1", start=5, stop=10)],
            excluded=[self.alt],
            frames=10,
        )

    def test_preserve_order_and_offsets(self):
        out, log = choose(self.src, lambda r: ["hand"] if r["integration"] == "a1" else [])
        self.assertTrue(log[0]["promote"])
        self.assertEqual(out["frames"], 13)
        self.assertEqual(out["train"][1]["start"], 8)
        self.assertEqual(out["excluded"][0]["integration"], "a1")
        self.assertEqual(choose(out, lambda r: [])[0], out)
        for block in ([], ["pickup.tangent_m"]):
            self.assertEqual(choose(self.src, lambda r: block)[0], self.src)

    def test_never_admit(self):
        for kwargs in (
            dict(flags=["collision"]),
            dict(reason="quality"),
            dict(proxy=True),
            dict(source_sha256="b"),
            dict(integration="b1"),
            dict(task="bin"),
        ):
            src = dict(self.src, excluded=[dict(self.alt, **kwargs)])
            self.assertEqual(
                choose(src, lambda r: ["x"] if r["integration"] == "a1" else [])[0], src
            )
        self.assertFalse(
            eligible(
                dict(self.inc, task="faucet", faucet=dict(first_native=4, source_stop=5)),
                dict(self.alt, task="faucet", faucet=dict(first_native=5, source_stop=5)),
            )
        )
        self.assertFalse(
            eligible(
                dict(self.inc, task="can", can=dict(reencoded=True)),
                dict(self.alt, task="can", can=dict(reencoded=False)),
            )
        )

    def test_paired_inputs_and_strict_proof(self):
        folder = ROOT / "experiments/2026-12/14/20261214_0648_humano_replay"
        audit = read(folder / "execution_audit.json")
        self.assertTrue(audit["passed"])
        for ep in [0, 7, 48]:
            parent, trial, prior = baseline(ep)
            c = folder / "cases" / f"dojo_H04-{ep}-refine50"
            side = read(c / "profile.json")["refined_side"]
            chosen = c / audit["cases"][c.name]["selected"]
            proof = read(chosen / "replay.json")
            self.assertTrue(proof["certified"] and proof["matched"]["washer_fidelity"])
            m = model(c)
            with (
                np.load(parent / "input.npz") as old,
                np.load(c / "input.npz") as new,
                np.load(c / "reference.npz") as ref,
                np.load(chosen / "frames.npz") as z,
            ):
                np.testing.assert_array_equal(new["body"], old["body"])
                np.testing.assert_array_equal(new["initial"], old["initial"])
                np.testing.assert_array_equal(
                    new["hands"], adjusted(m, old["hands"], ref["measured"], side, 0.5)
                )
                inactive = slice(0, 7) if side else slice(7, None)
                np.testing.assert_array_equal(new["hands"][:, inactive], old["hands"][:, inactive])
                self.assertEqual(digest(z["qpos"]), proof["trace_sha"])
                result = metrics(m, ref, z["qpos"])
                self.assertEqual(result, proof["washer_fidelity"])
                self.assertTrue(prior["flags"] and not result["flags"])
