"""Offline red-can source and admission checks. Does not call mj_step."""

from pathlib import Path
import sys, unittest
import numpy as np

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from openhlm import source, score, TOP, HALF, HEIGHT, DIGESTS, STORE
from sonic_transfer.common import read, sha, ROOT
from tools.review_openhlm import review


class OpenHLM(unittest.TestCase):
    def setUp(self):
        i = np.arange(400)
        self.row = dict(closure=45, release=175, pad_xy=[1.1, 0.4])
        x = np.zeros((400, 7))
        x[:, 0] = np.interp(i, [0, 110, 240, 370], [0, 1, 1, 0.02])
        x[:280, 3] = 1
        x[280:, 6] = 1
        v = np.zeros_like(x)
        v[:, 3] = 1
        v[:, 0] = 1.1
        v[:, 1] = np.interp(i, [155, 205], [0, 0.4])
        v[:, 2] = TOP + HALF + np.interp(i, [120, 140, 210, 230], [0, 0.09, 0.09, HEIGHT])
        self.args = dict(
            x=x,
            q=v,
            opp=(i >= 110) & (i <= 240),
            right=(i >= 100) & (i <= 245),
            left=i < 0,
            support=i >= 230,
        )

    def audit(self, **changes):
        return score(self.row, **(self.args | changes))["warnings"]

    def test_sequence(self):
        self.assertFalse(self.audit())
        self.assertIn("no_timed_right_grasp_and_transport", self.audit(opp=np.zeros(400, bool)))
        self.assertIn("not_released_over_pad", self.audit(right=np.ones(400, bool)))
        self.assertIn("unintended_contact_or_reset", self.audit(left=np.ones(400, bool)))

    def test_upright_and_support(self):
        self.assertIn("not_stable_on_pad", self.audit(support=np.zeros(400, bool)))
        self.args["q"][-1, 3:] = [0, 1, 0, 0]
        self.assertIn("not_stable_on_pad", self.audit())

    def test_overhang(self):
        self.args["q"][-50:, 1] += 0.09
        self.assertIn("not_stable_on_pad", self.audit())

    def test_turn_and_return(self):
        self.args["x"][-1, 3:] = [1, 0, 0, 0]
        self.assertIn("approach_turn_or_return", self.audit())
        self.args["x"][-1] = self.args["x"][285]
        self.assertIn("approach_turn_or_return", self.audit())

    def test_public_sources(self):
        hashes = {r["path"]: r["lfs"]["oid"] for r in read(STORE / "chunk.json")}
        for ep in DIGESTS:
            row, pose, wrap = source(ep)
            self.assertEqual(hashes[row["source_key"]], sha(row["raw"]))
            self.assertEqual(pose.shape, (len(wrap), 36))
            self.assertLess(row["closure"], row["release"])
            self.assertGreater(wrap[row["closure"]], 0.5)
            self.assertLess(wrap[row["release"]], 0.5)

    def test_review_only(self):
        catalog = read(here / "review_catalog.json")
        chosen = [r for r in catalog["new"] if r["source"] == "OpenHLM"]
        self.assertEqual(len(chosen), 1)
        train = read(here / "training.json")["train"]
        self.assertFalse(any(r["source_sha256"] == chosen[0]["sha"] for r in train))
        for r in [*chosen, *[a for a in catalog["duplicates"] if a["source"] == "OpenHLM"]]:
            p = Path(r["path"])
            pq = (
                Path(r["root"]) / r["dataset"] / f"data/chunk-000/episode_{r['episode']:06}.parquet"
            )
            a = review(p, pq)
            self.assertEqual(r["review"]["geometry"], a)
            self.assertFalse(a["training_allowed"])
            self.assertEqual(a["opposed_elevated_ticks"], a["elevated_ticks"])
            self.assertEqual(a["stable_pad_ticks"], a["post_release_ticks"])
            self.assertEqual(a["integration"], r["integration"])
            self.assertTrue(r["proxy"] and r["split"] == "review")
            self.assertEqual(
                a["late_robot_contacts"], 2 if r["source_id"].endswith("route175") else 0
            )

    def test_planner_scope(self):
        d = ROOT / "experiments/2026-12/14"
        old = d / "20261214_0301_humano_replay/cases/openhlm_redcan-32-wrist100"
        p = d / "20261214_0305_humano_replay/cases/openhlm_redcan-32-route115"
        for k in ["input.npz", "reference.npz", "scene.xml"]:
            self.assertEqual(sha(old / k), sha(p / k))
        a = read(p / "try00/result.json")
        self.assertEqual(a["mode0_ticks"], 1672)
        self.assertEqual([v["tick"] for v in a["planner_calls"]], list(range(1270, 1672, 15)))
        self.assertEqual(a["environmental"], {})
        self.assertEqual(
            a["can_diagnostics"][:9], read(old / "try00/result.json")["can_diagnostics"][:9]
        )


if __name__ == "__main__":
    unittest.main()
