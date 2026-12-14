"""Fail closed if proxy and training records are ever mixed."""

from pathlib import Path
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.flywheel_coverage import reconcile


class Coverage(unittest.TestCase):
    def setUp(self):
        self.r = dict(source_id="a", task="bin", integration="hash", experiment_id="run")
        self.c = dict(
            source_id="a",
            task="bin",
            integration="hash",
            experiment="run",
            proxy=False,
            keep=True,
            motion_flags=[],
            flags=[],
        )

    def test_mixed_identity(self):
        self.assertEqual(reconcile(self.r, self.c, True), [])
        with self.assertRaisesRegex(Exception, "contact identity"):
            reconcile(self.r, dict(self.c, integration="bad"), True)

    def test_motion_exclusion(self):
        contact = dict(self.c, motion_flags=["arm_rad.left.p95"], keep=False)
        self.assertEqual(reconcile(self.r, contact, False), ["arm_rad.left.p95"])
        with self.assertRaisesRegex(Exception, "selection mismatch"):
            reconcile(self.r, contact, True)

    def test_proxy_and_contact_review(self):
        r = dict(
            self.r,
            split="review",
            proxy=True,
            review=dict(training_allowed=False, carry=dict(warnings=["inverted_bag"])),
        )
        c = dict(self.c, proxy=True, keep=False, motion_flags=["review_only"])
        self.assertEqual(reconcile(r, c, False), ["inverted_bag", "review_only"])
        for a, b, selected in [
            (dict(r, split="train"), c, False),
            (r, c, True),
            (r, dict(c, keep=True), False),
        ]:
            with self.assertRaisesRegex(Exception, "proxy leakage"):
                reconcile(a, b, selected)
