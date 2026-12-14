from pathlib import Path
import sys, unittest, tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soap import judge, project, cues
from tools.contact_quality import issues


class Soap(unittest.TestCase):
    def setUp(self):
        self.up = np.r_[np.zeros(95), np.ones(56)]
        self.s = np.zeros((600, 3))
        self.s[400:, 0] = 4.9
        self.f = np.zeros(600, bool)
        self.f[300:350] = True
        self.v = np.zeros_like(self.up)

    def flags(self):
        return judge(self.up, self.v, self.v, self.s, self.f)["warnings"]

    def test_stable(self):
        self.assertEqual(self.flags(), [])
        self.up[-51] = 0.91
        self.assertIn("upright", self.flags())
        self.v[-1] = 0.081
        self.assertIn("stable", self.flags())

    def test_false_support(self):
        self.s[400, 0] = 0
        self.s[-1, 1:] = 1
        self.assertEqual(self.flags(), ["base_support", "released", "no_other_support"])

    def test_no_finger(self):
        self.f[:] = False
        self.assertIn("manipulation", self.flags())

    def test_contact_path(self):
        a = dict(
            scope="free",
            lift=None,
            pickup=dict(samples=12, intervals=10, tangent_m=0.02),
            late=dict(observed=50, robot_ticks=0),
        )
        self.assertEqual(issues("soap", a), [])
        a["pickup"]["tangent_m"] = 0.041
        self.assertIn("pickup.tangent_m", issues("soap", a))

    def test_projection(self):
        h = np.zeros((120, 14))
        h[30:70, [10, 12]] = 1
        self.assertEqual(cues(h), (30, 70))
        p = np.zeros((220, 2, 4, 3))
        p[91:105, 1, :, 0] = 0.9
        np.testing.assert_allclose(
            project(dict(closure=30, grasp_site=[0.8, 0, 0.9]), p), [-0.1, 0]
        )
        h[80:100, [10, 12]] = 1
        with self.assertRaises(ValueError):
            cues(h)

    def test_hand_scope(self):
        from soap_refine import hand

        cmd = np.ones((200, 14))
        observed = np.zeros((100, 14))
        for pct in (50, 75):
            y = hand(cmd, observed, 25, 75, pct)
            self.assertTrue(np.all(y[:90] == 1) and np.all(y[140:] == 1))
            self.assertTrue(np.all(y[:, :7] == 1) and np.all(y[90:140, 7:] == 1 - pct / 100))
            self.assertTrue(np.all(cmd == 1))
        with self.assertRaises(ValueError):
            hand(cmd, observed, 70, 65, 50)

    def test_parent_selector(self):
        from adapters import cases

        [(name, func, args)] = list(cases(["dojo:H05-0-0925mix50-0927raise20"]))
        self.assertEqual(name, "dojo_H05-0-0925mix50-0927raise20")
        self.assertEqual(args, (0, "0927", "-0925mix50", "raise", 20))

    def test_counter_evidence_required(self):
        from tools.dataset import validate

        proof = dict(
            integration="a",
            warnings=[],
            first_finger=120,
            last_robot_tick=162,
            closure=125,
            release=155,
            tail_min_up=1,
            tail_speed=0.01,
            tail_spin=0.1,
            min_base_N=4.9,
            max_robot_N=0.0,
            max_other_N=0.0,
            grip_peak=40.0,
            external_peak=9.0,
        )
        row = dict(
            dataset="train/external/soap",
            source_sha256="b",
            integration="a",
            task="soap",
            source="HumanoidDojo",
            measured_hand=True,
            flags=[],
            start=0,
            stop=230,
            frames=230,
            source_frames=130,
            soap=proof,
        )
        validate([row], 230)
        for edit in [
            dict(min_base_N=0),
            dict(max_robot_N=1.0),
            dict(last_robot_tick=180),
            dict(max_other_N=4.9),
            dict(external_peak=10.001),
        ]:
            with self.assertRaises(ValueError):
                validate([dict(row, soap={**proof, **edit})], 230)

    def test_sequenced_parent(self):
        from adapters import cases

        [(_, _, args)] = list(cases(["dojo:H05-0-0925mix50-0932_02back80"]))
        self.assertEqual(args, (0, "0932_02", "-0925mix50", "back", 80))

    def test_sliding_is_required_even_for_descendants(self):
        from runner import publishable
        from adapters import cases

        row = dict(accepted=True, soap={"warnings": []})
        self.assertFalse(publishable(row))
        self.assertFalse(publishable(dict(row, soap_contact={"flags": ["pickup.tangent_m"]})))
        self.assertFalse(publishable(dict(row, soap_contact={"flags": ["late_robot_contact"]})))
        self.assertTrue(publishable(dict(row, soap_contact={"flags": []})))
        [(_, _, args)] = list(
            cases(
                [
                    "dojo:H05-0-0925mix50-0927back80-0932raise02-0934clear30-0936floor95-0958back60-1017brake100"
                ]
            )
        )
        self.assertEqual(args[1], "1017")
        self.assertEqual(args[-2:], ("brake", 100))
