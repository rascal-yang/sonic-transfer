"""Static checks on saved forces, plans and indexes. No dynamics integration."""

import unittest, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mp_can as mp
from adapters import cases
from tools.training import select, here
from tools.dataset import validate
from sonic_transfer.common import read
from copy import deepcopy


class TestMP(unittest.TestCase):
    def test_single_factor(self):
        def plan(key):
            _, fn, args = next(cases(["mp:can-216-roll11" + key]))
            with tempfile.TemporaryDirectory() as tmp:
                return fn(Path(tmp), *args)

        a, b, c = map(plan, ["", "-p10", "-p10-e10"])
        for old, new, col in ((a, b, 22), (b, c, 32)):
            np.testing.assert_array_equal(old[1], new[1])
            np.testing.assert_array_equal(old[3], new[3])
            self.assertEqual(np.where(np.any(old[2] != new[2], axis=0))[0].tolist(), [col])
        with self.assertRaises(ValueError):
            plan("-p15-e10")

    def test_audit(self):
        p, _, _, q, *_ = mp.inputs(217)
        m = mp.model(p.parent)
        data = dict(np.load(p / "evidence.npz"))
        x = np.vstack([q, data["qpos"]])
        v = np.zeros((len(x), m.nv))
        v[1:, 49:55] = data["vel"]

        def check(f, o):
            a = read(p / "replay.json")
            return mp.assess(m, a, x, v, data["left"][:, None, :], zip(f, o))

        f = data["forces"]
        o = data["other"]
        good = check(f, o)
        self.assertTrue(good["physical"])
        self.assertEqual(good["settle"], read(p / "replay.json")["settle"])
        bad = f.copy()
        bad[-4:, :2] = 0
        bad[-4, 0] = bad[-3, 1] = 1.0
        separated = check(bad, o)
        self.assertFalse(separated["physical"])
        self.assertFalse(separated["can_audit"]["terminal_simultaneous"])
        self.assertEqual(separated["settle"], good["settle"])
        left = o.copy()
        left[0, 0] = 1
        self.assertFalse(check(f, left)["physical"])

    def test_selection(self):
        base = dict(source_sha256="x", task="can", frames=330, flags=[])
        old = dict(base, integration="old", can=dict(strict_flags=["wrist_m.left.p95"]))
        new = dict(base, integration="new", can=dict(strict_flags=[]))
        for a, b in ((new, "new"), (dict(new, flags=["can_terminal_geometry"]), "old")):
            out = select([old, a])
            self.assertEqual(out["frames"], 330)
            self.assertEqual(out["train"][0]["integration"], b)

    def test_reader(self):
        rows = read(here / "training.json")["train"]
        certified = [r for r in rows if r["task"] == "can" and r["can"]["reencoded"]]
        self.assertGreaterEqual(len(certified), 2)
        for r in certified:
            row = dict(deepcopy(r), start=0, stop=r["frames"])
            validate([row], r["frames"])
            row["can"]["force"]["no_left_target"] = False
            with self.assertRaises(ValueError):
                validate([row], r["frames"])


if __name__ == "__main__":
    unittest.main()
