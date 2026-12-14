"""No stepping. Check held-out splits, selector bindings and reconstructed controls."""

import tempfile, unittest, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dojo_batch import HERE, read, selection, pending
from adapters import cases
from sonic_transfer.common import digest, save
from simple_batch import require_seed

SETS = [
    (HERE / "manifests/simple_faucet_ranked.json", "simple:faucet", 97, 96),
    (HERE / "manifests/grail_ranked.json", "grail:bottle", 20, 16),
]


class TestRanked(unittest.TestCase):
    def test_split(self):
        seen = set()
        for p, code, total, eligible in SETS:
            c = read(p)["cohorts"][code]
            self.assertEqual(len(c["rows"]), total)
            for r in c["rows"]:
                self.assertNotIn(r["raw_sha"], seen)
                self.assertNotEqual(r["raw_sha"], c["seed_sha"])
                seen.add(r["raw_sha"])
                self.assertIn(r["status"], ("eligible", "excluded"))
            ranked = selection(p, code, 1, eligible)
            self.assertEqual(len(set(v["selector"] for v in ranked)), eligible)
            self.assertTrue(all(v["status"] == "eligible" for v in ranked))
            with self.assertRaises(ValueError):
                selection(p, code, 1, eligible + 1)

    def test_source_guard(self):
        for selector in [
            "simple:faucet-539-transfer",
            "simple:faucet-540-transfer",
            "grail:alcohol_11__000-transfer",
            "grail:unknown__001-transfer",
        ]:
            with self.assertRaises(ValueError):
                list(cases([selector]))

    def test_drift(self):
        for p, code, _, _ in SETS:
            for change in ["pin", "duplicate", "selector"]:
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / "manifest.json"
                    data = read(p)
                    rows = data["cohorts"][code]["rows"]
                    if change == "pin":
                        data["fingerprints"] = {}
                    elif change == "duplicate":
                        rows[0]["raw_sha"] = rows[1]["raw_sha"]
                    else:
                        rows[0]["selector"] = rows[1]["selector"]
                    save(out, data)
                    with self.assertRaises(ValueError):
                        selection(out, code, 1, 1)

    def test_reconstruct(self):
        require_seed([])
        for p, code, _, _ in SETS:
            r = selection(p, code, 1, 1)[0]
            name, fn, args = next(cases([r["selector"]]))
            self.assertEqual(name, r["selector"].replace(":", "_"))
            with tempfile.TemporaryDirectory() as td:
                _, q, b, h = fn(Path(td), *args)
                self.assertEqual(
                    [digest(v) for v in (q, b, h)],
                    [r[k + "_sha"] for k in ("initial", "body", "hand")],
                )

    def test_resume(self):
        p, code, *_ = SETS[0]
        self.assertEqual(pending(selection(p, code, 1, 12)), [False] * 12)


if __name__ == "__main__":
    unittest.main()
