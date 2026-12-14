import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import autoqueue as q
import efficiency as e
import efficiency_queue as c


class Search(unittest.TestCase):
    def test_cases(self):
        def result(**kw):
            return dict(status="complete", physical=False, **kw)

        self.assertEqual(e.classify([result()]), "miss")
        self.assertEqual(e.classify([result(contact_frames=30)]), "slip")
        self.assertEqual(e.classify([result(flags=["grip_peak"])]), "impact")
        self.assertEqual(e.classify([dict(status="complete", physical=True)]), "fidelity")
        self.assertEqual(e.classify([dict(status="fall_or_floor")]), "incomplete")
        self.assertEqual(len(set(e.STENCIL)), 13)
        for recipes in e.ORDER.values():
            self.assertEqual(len(set(recipes)), 4)

    def test_budget(self):
        self.assertEqual((c.BUDGET, c.FINAL, q.LIMIT, e.RESERVE), (10800, 900, 600, 60))
        self.assertEqual(c.capacity(12, 20, 40, 3), 12)
        self.assertEqual(c.capacity(6, 20, 40, 3), 8)
        self.assertEqual(c.capacity(10, 95, 40, 3), 8)
        self.assertEqual(c.capacity(10, 20, 4, 3), 8)
        self.assertEqual(c.capacity(6, 30, 40, 0), 6)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            f = p / "0000"
            f.mkdir()
            q.save(f / "current.json", dict(clock=dict(deadline=560)))
            with patch.object(c.time, "monotonic", return_value=500):
                c.recover(p / "plan.json", 0)
            x = q.read(f / "result.json")
            self.assertEqual(x["remaining_at_recovery_s"], 60)
            self.assertEqual(x["status"], "interrupted")
            c.recover(p / "plan.json", 0)
            self.assertEqual(q.read(f / "result.json"), x)


class Metrics(unittest.TestCase):
    def test_relaxed_precheck_preserves_other_gates(self):
        import math
        from tools.grail_sensitivity import matching

        issues = ["bottle.max_height_error_m", "bottle.max_axis_error_rad"]
        t = dict(physical=True, accepted=True, strict_precheck=dict(issues=issues),
                 axis_error_rad=dict(maximum=math.radians(20)), height_error_m=dict(maximum=0.075))
        hits = set(matching(t))
        self.assertIn("20deg_7.5cm", hits)
        self.assertTrue(hits.isdisjoint({"15deg_5cm", "20deg_5cm", "15deg_7.5cm", "verified"}))
        issues.append("slip")
        self.assertEqual(list(matching(t)), ["physical", "basic"])
        self.assertEqual(list(matching(dict(t, accepted=False))), ["physical"])
        self.assertEqual(list(matching(dict(t, physical=False))), [])

    def test_untried_and_retries(self):
        from tools.efficiency_report import summarize

        rows = [
            dict(status="undispatched", attempted=False),
            dict(
                status="verified",
                attempted=True,
                strict=True,
                frames=300,
                attempts=27,
                physical=True,
                first_physical="G",
                strict_stage="local",
                elapsed_s=32,
            ),
            dict(status="timeout", attempted=True, attempts=3, elapsed_s=600),
        ]
        a = summarize(rows, 7200)
        self.assertEqual(a["physical_rate"], 0.5)
        self.assertEqual(a["strict_rate"], 0.5)
        self.assertEqual(a["strict_hour"], 0.5)
        self.assertEqual(a["attempts"], 30)
        self.assertEqual(a["frames_hour"], 150)
        self.assertEqual(a["valid"], 3)
        self.assertEqual(a["physical_increment"]["G"], 1)
        self.assertEqual(a["strict_increment"]["local"], 1)

    def test_augmented_dedup(self):
        from tools.extend_campaign import select, weave

        a = [
            dict(
                status="eligible",
                selector="mp:can-" + k,
                raw_sha=k,
                score=0.0,
                frames=5,
                signature={},
            )
            for k in "aabc"
        ]
        jobs = select("mp", a, {"b"})
        self.assertEqual([j["row"]["raw_sha"] for j in jobs], ["a", "c"])
        self.assertEqual(weave([["1", "2"], ["3"], ["4", "5"]]), list("13425"))
