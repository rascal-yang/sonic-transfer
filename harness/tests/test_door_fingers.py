"""Check the I04 hand-only change without stepping physics."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import publishable
from tools.door_candidates import cue
from tools.door_general import BASE, TRIAL, cohort, apply_hand


class FingerTransfer(unittest.TestCase):
    def test_window(self):
        h = np.zeros((9, 14))
        k = h.copy()
        h[:, [10, 12]] = 0.5
        k[:, [10, 12]] = 0.6
        self.assertIsNone(cue(h, k))
        h[:, [10, 12]] = 0.55
        k[[2, 7]] = 0.4
        np.testing.assert_array_equal(cue(h, k), np.arange(3, 7))

    def test_veto(self):
        self.assertFalse(
            publishable(dict(accepted=True, door_fidelity={"flags": ["hand_rad.right.p95"]}))
        )
        self.assertTrue(publishable(dict(accepted=True, door_fidelity={"flags": []})))

    def test_unseen(self):
        self.assertEqual([x["episode"] for x in cohort()[:2]], [44, 20])

    def test_commands(self):
        for ep in [47, 48]:
            with self.subTest(ep=ep), tempfile.TemporaryDirectory() as tmp:
                _, q, b, h = apply_hand(Path(tmp), ep, 50)
                with (
                    np.load(BASE / f"cases/dojo_I04-{ep}-fingers50/input.npz") as new,
                    np.load(TRIAL / f"cases/dojo_I04-{ep}-transfer/input.npz") as old,
                ):
                    for key, value in (("body", b), ("initial", q), ("hands", h)):
                        np.testing.assert_array_equal(new[key], value)
                        if key != "hands":
                            np.testing.assert_array_equal(old[key], value)
                    np.testing.assert_array_equal(old["hands"][:, :7], h[:, :7])
                    self.assertFalse(np.array_equal(old["hands"][:, 7:], h[:, 7:]))

    def test_local_retry(self):
        from door_local import sites, verify, parent
        from runner import proposals
        from sonic_transfer.common import read

        row = {"door_local": {"sites": sites(), "weight": 80}, "transfer_sites": [[0.1, 0.1]]}
        offsets = proposals(None, row, None)
        self.assertEqual(offsets[0], [0.0, -0.003])
        self.assertEqual(len(set(map(tuple, offsets))), 13)
        self.assertNotIn([0.0, 0.0], offsets)
        self.assertLessEqual(np.abs(offsets).max(), 0.01)
        a = read(parent(80) / "try00/result.json")
        verify(row, a)
        with self.assertRaises(ValueError):
            verify(row, dict(a, force_sha="drift"))

    def test_task_isolation(self):
        from dynamics_guard import verify_isolated_soap_additions

        old = (TRIAL / "snapshot/sonic-transfer/harness/dynamics.py").read_text()
        new = (Path(__file__).resolve().parents[1] / "dynamics.py").read_text()
        verify_isolated_soap_additions(old, new)
        for bad in (new + "\n", new.replace('if task == "soap":', 'if task == "warehouse":', 1)):
            with self.assertRaises(ValueError):
                verify_isolated_soap_additions(old, bad)

    def test_guided_dynamics_match(self):
        from dynamics_guard import verify_input
        from sonic_transfer.common import read, sha

        root = Path(__file__).resolve().parents[1]
        record = {"cases": [{"task": "warehouse"}], "pipeline": {}}
        files = []
        pins = read(BASE / "hashes.json")
        verify_input(root / "dynamics.py", pins, BASE, record, files)
        self.assertEqual(sha(files[0]), record["pipeline"]["warehouse_dynamics_check"]["old"])
        record["cases"].append({"task": "soap"})
        with self.assertRaises(ValueError):
            verify_input(root / "dynamics.py", pins, BASE, record, files)

    def test_faucet_compatibility(self):
        from dynamics_guard import verify_input
        from tools.faucet_transfer import BASE as faucet
        from sonic_transfer.common import read, sha

        current = Path(__file__).resolve().parents[1] / "dynamics.py"
        pins = read(faucet / "hashes.json")
        record = {"cases": [{"task": "faucet"}], "pipeline": {}}
        verify_input(current, pins, faucet, record, [])
        self.assertEqual(record["pipeline"]["faucet_dynamics_check"]["new"], sha(current))
        for invalid in ("soap", "unsupported"):
            record["cases"][0]["task"] = invalid
            with self.assertRaises(ValueError):
                verify_input(current, pins, faucet, record, [])
