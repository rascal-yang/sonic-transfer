import sys, unittest, tempfile, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.strict_index import timing, proof, sha


class StrictExport(unittest.TestCase):
    def test_boundary(self):
        r = dict(task="faucet", faucet=dict(first_native=294, source_stop=294))
        self.assertFalse(timing(r)["during_source"])
        self.assertEqual(timing(r)["hold_ticks_to_target"], 1)
        r["faucet"]["first_native"] = 293
        self.assertTrue(timing(r)["during_source"])
        self.assertIsNone(timing(dict(task="marker")))

    def test_certificate(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "experiment.json").write_text("{}")
            (p / "contract.sha256").write_text(
                json.dumps({"experiment.json": sha(p / "experiment.json")})
            )
            fields = dict(frames=2, episode=0, dataset="train/external/x", integration="i")
            row = dict(**fields, verification=temp, experiment_id="id", root=temp)
            hit = dict(**fields, accepted=True, match=True, experiment="id", steps=8)
            audit = p / "execution_audit.json"

            def cases(entries):
                audit.write_text(json.dumps(dict(passed=True, published=temp, results=entries)))

            cases([hit])
            self.assertEqual(proof(row), sha(audit))
            for records in (
                [],
                [hit, hit],
                [dict(hit, steps=7)],
                [dict(hit, match=False)],
                [dict(hit, episode=3)],
                [dict(hit, accepted=False)],
            ):
                cases(records)
                with self.assertRaises(ValueError):
                    proof(row)
