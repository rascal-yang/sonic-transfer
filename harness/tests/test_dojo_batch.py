"""Preflight, provenance, frozen template, and selector tests. No integration."""

import sys, unittest, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch
from dojo_batch import HERE, START, WARE, KEY, read, sha, json, selection, match_door, bind
from dojo_screen import door, recipe
from adapters import cases
from sonic_transfer.common import digest, save
from warehouse_reset import sites

manifest = HERE / "manifests/dojo106.json"


class TestBatch(unittest.TestCase):
    def test_source_split(self):
        data = read(manifest)["cohorts"]
        seen = set()
        for code, first in START.items():
            c = data[code]
            self.assertEqual([r["episode"] for r in c["rows"]], list(range(first, 50)))
            for r in c["rows"]:
                self.assertIn(r["status"], ("eligible", "excluded"))
                self.assertNotIn(r["raw_sha"], seen)
                seen.add(r["raw_sha"])
                self.assertNotEqual(r["raw_sha"], c["seed_sha"])
            for r in selection(manifest, code, 1, 4):
                name, f, args = next(cases([r["selector"]]))
                self.assertEqual(
                    (name, f, args),
                    (r["selector"].replace(":", "_"), recipe(code)[0], (r["episode"],)),
                )
        self.assertEqual(len(seen), 106)

    def test_range(self):
        for a, b in [(0, 1), (1, -1), (1, 35), (34, 2)]:
            with self.assertRaises(ValueError):
                selection(manifest, "O03", a, b)
        self.assertEqual(selection(manifest, "H01", 1, 2)[1], selection(manifest, "H01", 2, 1)[0])

    def test_manifest_drift(self):
        spec = dict(manifest=str(manifest), sha256=sha(manifest), code="O03", first=1, count=1)
        r = selection(manifest, "O03", 1, 1)[0]
        row = {**r, "name": r["selector"].replace(":", "_")}
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {KEY: json.dumps(spec)}):
            p = Path(td)
            meta = dict(cases=[row], purpose=dict(known_confounders=[]))
            bind(p, meta, [])
            self.assertEqual(sha(p / "selection.json"), sha(manifest))
            for k in ("raw_sha", "initial_sha", "body_sha", "hand_sha", "name"):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    bind(p, dict(cases=[{**row, k: "changed"}]), [])

    def test_resume(self):
        from dojo_batch import launch

        with (
            patch("dojo_batch.pending", return_value=[False, True, True, False, True]),
            patch("dojo_batch.submit") as submit,
        ):
            launch(manifest, "O03", 2, 5)
            self.assertEqual([c.args[2:] for c in submit.call_args_list], [(3, 2), (6, 1)])
        with (
            patch("dojo_batch.pending", return_value=[False] * 4),
            patch("dojo_batch.submit") as submit,
        ):
            launch(manifest, "O03", 1, 4)
            submit.assert_not_called()

    def test_door(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            meta = read(WARE.parents[1] / "experiment.json")
            s = selection(manifest, "I04", 1, 1)[0]
            name = s["selector"].replace(":", "_")
            d = p / "cases" / name
            d.mkdir(parents=True)
            r, q, b, h = door(d, s["episode"])
            self.assertEqual(
                [digest(v) for v in (q, b, h)], [s[k + "_sha"] for k in ("initial", "body", "hand")]
            )
            r.update(
                name=name,
                raw_sha=sha(r["raw"]),
                prefix=65,
                tail=35,
                source_token_copy=0,
                source_token_mix=0,
            )
            meta["cases"] = [r]
            save(p / "physics.json", {name: read(WARE.parents[1] / "physics.json")[WARE.name]})
            self.assertEqual(r["transfer_sites"], sites(0))
            match_door(p, meta, [])
            r["transfer_sites"][0][0] += 0.001
            with self.assertRaises(ValueError):
                match_door(p, meta, [])


if __name__ == "__main__":
    unittest.main()
