"""First-exposure scheduling uses no simulation or export writes."""

from pathlib import Path
import json, sys, tempfile, unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import expand


def row(key):
    return dict(raw_sha=key, selector="dojo:" + key)


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


class Expansion(unittest.TestCase):
    def test_priority_and_holes(self):
        seen = {"b": [["run", "old", "audited"]], "c": [["run2", "other", "unverified"]]}
        r = expand.plan({"one": list(map(row, "abcde")), "two": list(map(row, "adcef"))}, seen, 2)
        self.assertEqual(r["one"]["counts"], dict(selected=2, pending=1, audited=1, unverified=1))
        self.assertEqual(
            [[v["rank"] for v in batch] for batch in expand.spans(r["one"]["selected"])], [[1], [4]]
        )
        self.assertEqual(
            [[v["raw_sha"] for v in batch] for batch in expand.spans(r["two"]["selected"])],
            [["e", "f"]],
        )
        self.assertEqual(r["two"]["counts"]["other_selection"], 2)
        with self.assertRaises(ValueError):
            expand.plan({}, seen, 0)

    def test_old_and_new(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root / "experiments/2026-12/14/20261214_0000_humano_replay"
            meta = p / "experiment.json"
            write(meta, dict(cases=[dict(name="dojo_x-other", raw_sha="x")]))
            self.assertEqual(expand.history(root, {"x"})["x"][0][-1], "unverified")
            self.assertFalse(expand.history(root, {"x"}, ignore=p))
            write(p / "contract.sha256", {"experiment.json": expand.sha(meta)})
            done = dict(attempts=10, selected=None)
            write(p / "cases/dojo_x-other/done.json", done)
            write(p / "execution_audit.json", dict(passed=True, cases={"dojo_x-other": done}))
            self.assertEqual(expand.history(root, {"x"})["x"][0][-1], "audited")
            write(p / "cases/dojo_x-other/done.json", dict(attempts=1))
            with self.assertRaisesRegex(ValueError, "prior case drift"):
                expand.history(root, {"x"})
            meta.write_text(meta.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "contract drift"):
                expand.history(root, {"x"})

    def test_bind_and_race(self):
        tool = Path(expand.__file__).resolve()
        selection = dict(code="H01", sha256="123", first=15)
        record = dict(
            cases=[dict(name="dojo_a", raw_sha="a")],
            purpose=dict(known_confounders=[]),
            source_selection=selection,
        )
        st = dict(
            code="H01",
            sha256="123",
            selected=[dict(rank=15, **row("a"))],
            implementation=expand.sha(tool),
        )
        with (
            patch.dict("os.environ", {expand.KEY: json.dumps(st)}),
            patch.object(expand, "history", return_value={}) as hist,
        ):
            files = []
            expand.bind(None, record, files)
            self.assertIn(tool, files)
            self.assertEqual(record["first_exposure"], st)
            hist.return_value = {"a": [["p", "c", "unverified"]]}
            with self.assertRaisesRegex(ValueError, "new matching"):
                expand.bind(None, record, [])
            record["cases"][0]["raw_sha"] = "b"
            with self.assertRaisesRegex(ValueError, "selection drift"):
                expand.bind(None, record, [])

    def test_exact_boundaries(self):
        from tools.faucet_center import window_fits

        self.assertFalse(window_fits(95, 300))
        self.assertFalse(window_fits(96, 202))
        self.assertTrue(window_fits(96, 203))

    def test_same_inputs_under_two_methods(self):
        entries = expand.catalogue(["simple:balanced", "simple:faucet"])
        r = expand.plan(entries, {}, 100)
        balanced = r["simple:balanced"]
        self.assertEqual(balanced["counts"]["centering_window"], 5)
        self.assertEqual([x["rank"] for x in balanced["screened"]], [34, 36, 37, 38, 39])
        self.assertEqual(r["simple:faucet"]["counts"]["other_selection"], 71)
        self.assertTrue(
            {x["raw_sha"] for x in balanced["screened"]}.issubset(
                {x["raw_sha"] for x in r["simple:faucet"]["selected"]}
            )
        )
        unique = [v["raw_sha"] for p in r.values() for v in p["selected"]]
        self.assertEqual(len(set(unique)), len(unique))

    def test_retail_order_and_provenance(self):
        from retail_rank import INDEX, validate

        data = json.loads(INDEX.read_text())
        c = validate(data)
        rows = expand.catalogue(["R02"])["R02"]
        self.assertEqual(len(rows), 47)
        self.assertEqual(rows[11:13], c["rows"][11:13])
        self.assertEqual([r["episode"] for r in rows[11:13]], [19, 27])
        self.assertNotIn(48, [r["episode"] for r in rows])
        for key, bad in (
            ("selector", "dojo:R02-0"),
            ("distance", 0),
            ("raw_sha", rows[1]["raw_sha"]),
            ("scene_sha", "bad"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                with patch.dict(c["rows"][0], {key: bad}):
                    validate(data)
