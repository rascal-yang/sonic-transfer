"""Read-only paired controls and independent held-out centering checks."""

from pathlib import Path
import sys, tempfile, unittest, copy
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.faucet_center import center, parent, prepared
from tools.faucet_holdout import INDEX, ANCHOR, BASE, CODE, validate, read, build
from tools.training import select, here
from dojo_batch import selection
from simple_turn import build as direct
from sonic_transfer.source import model


class TestCentered(unittest.TestCase):
    def test_restore(self):
        p = parent(554)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            row, q, b, h = direct(tmp, 554)
            out, _ = center(model(tmp), b, row["closure"], 0)
            with np.load(p / "input.npz") as z:
                for key, actual in (("initial", q), ("body", out), ("hands", h)):
                    np.testing.assert_array_equal(z[key], actual)
            for k in [-1, 9, 16]:
                with self.assertRaises(ValueError):
                    center(model(tmp), b, row["closure"], k)

    def test_matched(self):
        with tempfile.TemporaryDirectory() as td:
            r, q, b, h = prepared(Path(td), 554, "auto")
            self.assertEqual(r["balance_cm"], 7)
            self.assertLess(r["nominal_wrist_p95_m"]["7"], r["nominal_wrist_p95_m"]["8"])
            with np.load(ANCHOR / "input.npz") as z, np.load(parent(554) / "input.npz") as u:
                np.testing.assert_array_equal(z["body"], b)
                np.testing.assert_array_equal(u["body"][:, :29], b[:, :29])
                np.testing.assert_array_equal(
                    u["body"][: r["closure"] - 29], b[: r["closure"] - 29]
                )
                np.testing.assert_array_equal(u["hands"], h)
                np.testing.assert_array_equal(u["initial"], q)

    def test_unseen(self):
        src = selection(INDEX, CODE, 1, 8)
        self.assertEqual([r["original_rank"] for r in src], list(range(21, 29)))
        self.assertFalse(
            set(x["raw_sha"] for x in src)
            & {v["raw_sha"] for v in read(BASE / "experiment.json")["cases"]}
        )
        with (
            patch(
                "tools.faucet_center.parent",
                side_effect=AssertionError("unexpected simulation dependency"),
            ),
            tempfile.TemporaryDirectory() as td,
        ):
            r, q, b, h = build(Path(td), src[0]["episode"])
            self.assertEqual(r["unshifted_sha"], src[0]["unshifted_sha"])
            self.assertEqual(
                r["balance_cm"],
                int(min(r["nominal_wrist_p95_m"], key=r["nominal_wrist_p95_m"].get)),
            )
        data = read(INDEX)
        for k in ("raw_sha", "hand_sha", "unshifted_sha", "cue", "selector"):
            changed = copy.deepcopy(data)
            changed["cohorts"][CODE]["rows"][0][k] = "changed"
            with self.assertRaises(ValueError):
                validate(changed)

    def test_quality_and_dedup(self):
        row = dict(task="faucet", frames=300, source_sha256="s", flags=[])
        verified = dict(first_native=255, source_stop=265, strict_flags=[])
        old = dict(
            row, integration="prior", faucet=dict(verified, strict_flags=["wrist_m.right.p95"])
        )
        new = dict(row, integration="new", faucet=verified)
        for r, chosen in [
            (new, "new"),
            (dict(new, flags=["lever_geometry"]), "prior"),
            (dict(new, faucet=dict(verified, first_native=265)), "prior"),
        ]:
            result = select([old, r])
            self.assertEqual(result["frames"], 300)
            self.assertEqual(result["train"][0]["integration"], chosen)
            self.assertEqual(len(result["excluded"]), 1)

    def test_proof(self):
        p = ANCHOR / "try01"
        a = read(p / "replay.json")
        self.assertTrue(a["exact"] and a["certified"] and a["matched"]["faucet_fidelity"])
        self.assertFalse(a["faucet_fidelity"]["flags"])
        bad = read(BASE / "cases/simple_faucet-543-centerauto/try01/replay.json")
        self.assertTrue(bad["certified"])
        self.assertEqual(bad["faucet_fidelity"]["flags"], ["hand_rad.right.p95"])
