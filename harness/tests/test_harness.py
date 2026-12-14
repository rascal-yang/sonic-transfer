import unittest
from pathlib import Path
import sys, json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gates import interaction, shape
from adapters import dojo, landmarks, A, cases
from external import grail, real
from sonic_transfer.common import HAND, BODY, indices, R, sha, read, ROOT
from sonic_transfer.source import model
import mujoco as mj


class TestAdmission(unittest.TestCase):
    def setUp(self):
        self.m = type("Model", (), {"joint": lambda self, n: type("J", (), {"qposadr": [0]})()})()
        self.f = np.zeros((480, 5))
        self.f[66 * 4 : 68 * 4, 0] = 1
        self.s = np.zeros((480, 5))
        self.a = {"end_speed": 0.1, "first_touch": 66}

    def test_washer_needs_direct_contact_and_stability(self):
        x = np.zeros((120, 1))
        x[68:] = 0.8

        def ok():
            return interaction(self.m, {"task": "washer"}, self.a, x, self.f, self.s)

        self.assertTrue(ok())
        x[-2] = 0.78
        self.assertFalse(ok())
        x[-2] = 0.8
        self.f[:] = 0
        self.assertFalse(ok())
        self.f[70 * 4 : 72 * 4] = 1
        self.assertFalse(ok())

    def test_carton_requires_opposite_sides(self):
        x = np.zeros((120, 7))
        x[:, 3] = 1
        x[:, 2] = 0.76
        x[70:, 2] = 0.90

        def ok():
            return interaction(self.m, {"task": "carton"}, self.a, x, self.f, self.s)

        self.s[65 * 4 :, 0] = 1
        self.assertFalse(ok())
        self.s[65 * 4 :, 1] = 1
        self.assertTrue(ok())
        x[-2, 2] = 0.76
        self.assertFalse(ok())

    def test_no_palm_only_lift(self):
        row = dict(
            task="bottle",
            object_start=[0, 0, 0.6],
            side=1,
            source_end_z=0.8,
            source_end_axis=[0, 0, 1],
        )
        x = np.zeros((120, 7))
        x[:, 3] = 1
        x[:, 2] = 0.6
        x[70:, 2] = 0.8
        self.s[66 * 4 :, 1] = 3

        def ok():
            return interaction(self.m, row, self.a, x, self.f, self.s)

        self.assertFalse(ok())
        self.s[66 * 4 :, 2:4] = 1
        self.assertTrue(ok())
        row["source_end_axis"] = [1, 0, 0]
        self.assertFalse(ok())
        row["source_end_axis"] = [0, 0, 1]
        x[-1, 2] = 0.5
        self.assertFalse(ok())

    def test_carry_needs_release_and_containment(self):
        row = dict(
            task="bin",
            lane="hiw",
            side=0,
            object_start=[0, 0, 0.3],
            bin_xy=[0.8, 0],
            bin_height=0.5,
        )
        x = np.zeros((120, 7))
        x[:, 3] = 1
        x[:, 2] = 0.3
        x[70:94, 2] = 0.8
        x[73:, 0] = 0.8
        x[94:, 2] = 0.08
        self.s[66 * 4 : 94 * 4, [0, 2, 3]] = 1

        def ok():
            return interaction(self.m, row, self.a, x, self.f, self.s)

        self.assertTrue(ok())
        x[-10:, 0] = 1.1
        self.assertFalse(ok())
        x[-10:, 0] = 0.8
        self.s[-1, 0] = 1
        self.assertFalse(ok())

    def test_stereo_bin_rejects_protrusion_and_contact(self):
        row = dict(
            task="bin",
            lane="hiw_stereo",
            side=0,
            object_start=[0, 0, 0.825],
            bin_xy=[0.6, 0],
            bin_height=0.26,
            bin_radius=0.16,
        )
        x = np.zeros((120, 7))
        x[:, 3] = 1
        x[:, 2] = 0.825
        x[70:94, 2] = 0.93
        x[75:, 0] = 0.6
        x[94:, 2] = 0.095
        self.s[66 * 4 : 94 * 4, [0, 2, 3]] = 1

        def ok():
            return interaction(self.m, row, self.a, x, self.f, self.s)

        self.assertTrue(ok())
        x[-20:, 2] = 0.19
        self.assertFalse(ok())
        x[-20:, 2] = 0.095
        x[-20:, 0] = 0.74
        self.assertFalse(ok())
        x[-20:, 0] = 0.6
        self.s[-1, 0] = 1
        self.assertFalse(ok())
        self.s[-1, 0] = 0
        self.s[:, 2] = 0
        self.assertFalse(ok())

    def test_hiws_scope_and_geometry(self):
        from hiw_intake import measured
        from clearance import swing
        from sonic_transfer.source import model

        day = ROOT / "experiments/2026-12/13"

        def path(tag, case):
            return day / f"20261213_{tag}_humano_replay/cases/hiw_8-11-{case}g78"

        t, r, phase, edges, _, g, _, _ = measured()
        self.assertEqual(len(t), 923)
        self.assertAlmostEqual(g["table_z"], 0.75)
        self.assertEqual(len(edges), 2)
        self.assertGreater(phase[400], 0.95)
        self.assertLess(phase[-1], 0.05)
        paths = [path("2112", ""), path("2121", "clear-"), path("2130", "lift-")]
        z = [np.load(p / "input.npz") for p in paths]
        for p, u in zip(paths, z):
            self.assertTrue(read(p / "profile.json")["proxy"])
            np.testing.assert_array_equal(u["hands"], z[0]["hands"])
            np.testing.assert_array_equal(u["body"][:, :22], z[0]["body"][:, :22])
        np.testing.assert_array_equal(z[0]["body"][65:], z[1]["body"][65:])
        b = z[2]["body"]
        c = swing(model(paths[2]), b, 285, 800, 1.45)
        np.testing.assert_array_equal(c[:286], b[:286])
        np.testing.assert_array_equal(c[800:], b[800:])
        np.testing.assert_array_equal(c[:, :7], b[:, :7])
        np.testing.assert_array_equal(c[:, 19:], b[:, 19:])
        self.assertGreater(abs(c - b).max(), 0.01)
        np.testing.assert_array_equal(c, np.load(path("2135", "swing145-") / "input.npz")["body"])

    def test_dojo_field_semantics_and_deformation(self):
        f, desc, r, h, k = dojo("H04")
        self.assertEqual(len(r), 580)
        self.assertLess(np.mean(abs(h[3:] - k[:-3])), 0.15)
        m = mj.MjModel.from_xml_path(str(R))
        x = np.zeros((len(r) + 101, m.nq))
        z = x[65 : 65 + len(r)]
        z[:, :7] = r[:, :7]
        z[:, indices(m, BODY)] = r[:, 7:]
        z[:, indices(m, HAND)] = k
        self.assertFalse(shape(m, r, k, x)[1])
        z[:, 0] += np.linspace(0, 0.6, len(r))
        self.assertIn("path_m", shape(m, r, k, x)[1])
        z[:, indices(m, BODY)[15:]] += 0.75
        flags = shape(m, r, k, x)[1]
        self.assertIn("wrist_local_m", flags)
        self.assertIn("joints_rad", flags)

    def test_external_times(self):
        for fn, n in [
            (lambda: grail(A / "grail/alcohol_0__000/source.npz"), 499),
            (lambda: real("hiw"), 2167),
            (lambda: real("trash"), 1616),
        ]:
            r, h, k = fn()
            self.assertEqual(r.shape, (n, 36))
            self.assertEqual(h.shape, (n, 14))
            self.assertTrue(np.isfinite(r).all() and np.isfinite(h).all())
            self.assertLess(abs(np.linalg.norm(r[:, 3:7], axis=1) - 1).max(), 0.0001)

    def test_grail_object_axes_and_table(self):
        from scipy.spatial.transform import Rotation

        for i, axis in enumerate([2, 1, 1, 1]):
            z = np.load(A / f"grail/alcohol_0__00{i}/source.npz")
            self.assertEqual(int(z["raw_long_axis"]), axis)
            self.assertEqual(np.argmax(np.ptp(z["vertices"], 0)), 2)
            obj = Rotation.from_quat(z["quat"])
            self.assertGreater(obj[0].as_matrix()[2, 2], 0.99)
            clearance = (
                obj[0].apply(z["vertices"])[:, 2].min()
                + z["obj"][0, 2]
                - z["table_pos"][2]
                - 0.5 * z["table_size"][2]
            )
            self.assertAlmostEqual(clearance, float(z["clearance"]), places=9)
            self.assertLess(abs(clearance), 1e-4)
            if i == 0:
                np.testing.assert_allclose(
                    obj[-1].as_matrix()[:, 2], [-0.59994826, 0.77239372, 0.20849465], atol=1e-7
                )

    def test_grail_selector(self):
        for name in ["grail:../test", "grail:alcohol_0__000-g99", "grail:alcohol_0__000-extra"]:
            with self.assertRaises(ValueError):
                list(cases([name]))
        self.assertEqual(
            list(cases(["grail:alcohol_0__002-g73"]))[0][2][:2], ("grail_gain73", "alcohol_0__002")
        )

    def test_grail_raw_convention_required(self):
        with self.assertRaises((KeyError, ValueError)):
            grail(A / "grail.npz")

    def test_marker_cannot_pass_on_support(self):
        import tempfile
        from adapters import dojobuild

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            row, q, r, h = dojobuild(folder, "O03", 0)
            m = model(folder)
            x = np.tile(q, (120, 1))
            i = m.joint("O11_free").qposadr[0]
            x[70:, i + 2] += 0.04
            sides = np.zeros((480, 6))
            sides[: 70 * 4, 5] = 0.23
            sides[67 * 4 :, 3] = 1.0

            def ok():
                return interaction(m, row, self.a, x, self.f, sides)

            self.assertTrue(ok())
            sides[-1, 5] = 0.2
            self.assertFalse(ok())
            sides[-1, 5] = 0
            x[-25, i + 2] -= 0.025
            self.assertFalse(ok())

    def test_trash_wbc_keeps_source_layout(self):
        import tempfile
        from external import transfer

        with tempfile.TemporaryDirectory() as temp:
            z = Path(temp)
            old, new = z / "old", z / "new"
            old.mkdir()
            new.mkdir()
            a, q, b, h = transfer(old, "trash")
            c, q2, b2, h2 = transfer(new, "trash_wbc")
            self.assertTrue(c["proxy"] and c["frames_changed"] == 88)
            self.assertEqual(sha(old / "scene.xml"), sha(new / "scene.xml"))
            np.testing.assert_array_equal(q, q2)
            np.testing.assert_array_equal(b, b2)
            self.assertFalse(np.array_equal(h, h2))
            self.assertLess(c["max_clamp_rad"], 0.005)

    def test_grasp_certification_and_video(self):
        src = ROOT / "experiments/2026-12/13/20261213_2047_humano_replay"
        p = src / "cases/grail_alcohol_0__001-y03-g78/try03"
        d = read(p / "result.json")
        self.assertTrue(d["accepted"] and d["quality"] and d["physical"])
        self.assertEqual(d["final_opposed"], 50)
        self.assertTrue(all(read(p / "replay.json")["matched"].values()))
        for f in read(src / "comparison_video_sources.json"):
            self.assertEqual(sha(f["path"]), f["sha256"])
            self.assertEqual(sha(f["shallow"]), f["sha256"])
            self.assertEqual(d["frames"], int(f["nb_read_frames"]))

    def test_catalog_hold_is_from_verified_states(self):
        from tools.review_hold import review

        index = read(A.parent / "catalog.json")
        items = [a for a in index["new"] if a["experiment_id"] == "20261213_2047_humano_replay"]
        self.assertEqual(len(items), 1)
        item = items[0]
        measurements = review(Path(item["path"]))
        self.assertEqual(measurements.pop("integration"), item["integration"])
        self.assertEqual(measurements, item["review"]["hold"])
        self.assertLess(measurements["last_0_5s_object_dz_m"], 0.0)
        self.assertEqual(len(index["new"]), len({a["sha"] for a in index["new"]}))

    def test_leg_planner_preserves_controls_and_source(self):
        day = ROOT / "experiments/2026-12/13"
        before = day / "20261213_2130_humano_replay/cases/hiw_8-11-lift-g78"
        initial = np.load(before / "input.npz")
        hashes = set()
        for ratio in [68, 100]:
            after = day / ("20261213_2146_humano_replay/cases/hiw_8-11-route%d-g78" % ratio)
            z = np.load(after / "input.npz")
            hashes.add(sha(after / "planned_legs.npy"))
            expected = initial["body"].copy()
            expected[:, 7:19] += (ratio / 100) * (
                np.load(after / "planned_legs.npy") - expected[:, 7:19]
            )
            np.testing.assert_array_equal(expected, z["body"])
            np.testing.assert_array_equal(initial["hands"], z["hands"])
            self.assertEqual(sha(before / "reference.npz"), sha(after / "reference.npz"))
            self.assertEqual(
                read(after / "profile.json")["route_audit"]["provider"], ["CPUExecutionProvider"]
            )
        self.assertEqual(len(hashes), 1)
        z = np.load(day / "20261213_2155_humano_replay/cases/hiw_8-11-withdraw-g78/input.npz")
        np.testing.assert_array_equal(z["body"][:, :29], initial["body"][:, :29])
        np.testing.assert_array_equal(z["body"][:314], initial["body"][:314])
        np.testing.assert_array_equal(z["body"][650:], initial["body"][650:])
        np.testing.assert_array_equal(z["hands"], initial["hands"])

    def test_step_scope_and_diagnostics(self):
        from step_path import paired

        day = ROOT / "experiments/2026-12/13"
        before = day / "20261213_2130_humano_replay/cases/hiw_8-11-lift-g78"
        old = np.load(before / "input.npz")
        case = day / "20261213_2209_humano_replay/cases/hiw_8-11-step42-g78"
        new = np.load(case / "input.npz")
        b, audit = paired(model(case), old["body"], 0.042)
        np.testing.assert_array_equal(new["body"], b)
        for s in (slice(0, 7), slice(19, 36)):
            np.testing.assert_array_equal(b[:, s], old["body"][:, s])
        for k in ("hands", "initial"):
            np.testing.assert_array_equal(old[k], new[k])
        self.assertLess(audit["joint_reference_p95"], 0.16)
        gait = read(case / "try00/result.json")["gait"]
        self.assertEqual(gait["sections"][1]["foot_clear_ticks"], [0, 0])
        self.assertEqual(gait["ten_ticks_over_10cm"], 359)

    def test_teleop_handoff_and_rejected_success(self):
        from mobile import MODE, PLAN, targets
        from sonic_transfer.common import digest

        day = ROOT / "experiments/2026-12/13"
        e = day / "20261213_2212_humano_replay"
        case = e / "cases/hiw_8-11-mobile115-g78"
        old = day / "20261213_2130_humano_replay/cases/hiw_8-11-lift-g78"
        self.assertEqual(sha(old / "input.npz"), sha(case / "input.npz"))
        src = np.load(case / "input.npz")["body"]
        m = model(case)
        a = read(case / "try00/result.json")
        self.assertEqual(a["mode"], MODE)
        self.assertEqual((a["mode0_ticks"], a["mode1_ticks"]), (270, 753))
        self.assertEqual([r["tick"] for r in a["planner_calls"]], list(range(270, 1023, 15)))
        self.assertEqual(
            a["loaded"][PLAN],
            [read(e / "runtime.json")["model_sha256"][PLAN], ["CPUExecutionProvider"]],
        )
        src[:, :2] += 1.5
        self.assertEqual(a["local_sha"], digest(targets(m, src)))
        trial = read(case / "try10/result.json")
        self.assertEqual(trial["token_sha"], a["token_sha"])
        self.assertEqual(trial["hand_sha"], a["hand_sha"])
        self.assertEqual(trial["mode"], "exact decoder replay")
        self.assertTrue(trial["contained"] and trial["physical"])
        self.assertFalse(trial["accepted"] or trial["quality"])
        self.assertIsNone(read(case / "done.json")["selected"])
        self.assertEqual(set(trial["flags"]), {"external_peak", "joints_rad"})

    def test_review_release_isolated_and_exact(self):
        here = Path(__file__).resolve().parents[1]
        review = read(here / "review_catalog.json")
        row = next(x for x in review["new"] if x["experiment_id"] == "20261213_2226_humano_replay")
        root = Path(row["root"])
        self.assertFalse(read(root / "review_only.json")["training_allowed"])
        self.assertFalse((root / "train").exists())
        self.assertTrue(row["proxy"] and row["split"] == "review")
        train = read(here / "catalog.json")
        self.assertTrue(
            all(
                r["split"] == "train" and not r.get("proxy") and r["path"] != row["path"]
                for group in train.values()
                for r in group
            )
        )
        proof = read(root / "verification.json")
        for rel, v in proof["files"].items():
            self.assertEqual(sha(root / rel), v)
        result = read(Path(row["path"]) / "result.json")
        self.assertTrue(result["accepted"] and result["contained"] and not result["flags"])
        check = next(a for a in proof["results"] if a["episode"] == row["episode"])
        self.assertEqual(check["integration"], result["integration_sha"])
        self.assertEqual(check["steps"], 4 * row["frames"])
        self.assertTrue(check["match"] and check["accepted"])
        for kind in ["video_sources", "comparison_video_sources"]:
            for v in read(Path(row["path"]).parents[2] / (kind + ".json")):
                self.assertEqual(sha(v["shallow"]), sha(v["path"]))
                self.assertEqual(sha(v["path"]), v["sha256"])
                self.assertEqual(int(v["nb_read_frames"]), row["frames"])

    def test_planner_offset_and_mode(self):
        from mobile import Mobile, FULL

        day = ROOT / "experiments/2026-12/13"
        before = day / "20261213_2219_humano_replay/cases/hiw_8-11-bend18-g78"
        case = day / "20261213_2226_humano_replay/cases/hiw_8-11-avoid05-g78"
        a = read(case / "try00/result.json")
        self.assertEqual(a["mode"], FULL)
        self.assertEqual((a["mode0_ticks"], a["mode1_ticks"]), (1023, 0))
        self.assertEqual(len(a["planner_calls"]), 51)
        self.assertEqual(sha(before / "input.npz"), sha(case / "input.npz"))
        b = np.load(case / "input.npz")["body"]
        m = model(case)
        old, new = [Mobile(m, b, read(x / "profile.json")["mobile"]) for x in (before, case)]
        np.testing.assert_array_equal(old.local, new.local)
        delta = old.path - new.path
        np.testing.assert_allclose(delta[615:851, 0], 0.05)
        np.testing.assert_array_equal(delta[:, 1], 0)
        np.testing.assert_array_equal(delta[:496], 0)
        np.testing.assert_array_equal(delta[931:], 0)
        trial = read(case / "try06/result.json")
        self.assertEqual(a["token_sha"], trial["token_sha"])
        self.assertEqual(trial["mode"], "exact decoder replay")
        self.assertTrue(trial["physical"] and trial["quality"])

    def test_limited_planning_window(self):
        from mobile import scheduled, mode_label, WINDOW
        from bag import treatment, planner

        cfg = planner(treatment("walk115"), {})
        self.assertEqual(list(scheduled(cfg, 1716)), list(range(740, 1250, 15)))
        self.assertEqual(list(scheduled(cfg, 740)), [])
        self.assertEqual(mode_label(cfg, 1716), WINDOW)
        self.assertEqual(planner(treatment("grip84"), {"mobile": cfg}), cfg)
        parent = ROOT / "experiments/2026-12/13" / treatment("grip74")["parent"]
        r = read(parent / "try00/result.json")
        self.assertEqual(r["mode"], WINDOW)
        self.assertEqual(len(r["planner_calls"]), 34)
        self.assertEqual(r["mode1_ticks"], 0)
        z = read(parent / "try06/result.json")
        self.assertTrue(z["carried"] and z["held_frames"] > 200)
        self.assertFalse(z["physical"] or z["above_bin"] or z["accepted"])
        self.assertEqual(z["token_sha"], r["token_sha"])
        self.assertEqual(z["hand_sha"], r["hand_sha"])

    def test_grip_intervention(self):
        from bag import transform, treatment

        config = treatment("grip74")
        parent = ROOT / "experiments/2026-12/13" / config["parent"]
        row = read(parent / "profile.json")
        with np.load(parent / "input.npz") as z:
            x, u = transform(None, z["body"], z["hands"], row, config)
            np.testing.assert_array_equal(x, z["body"])
            h = z["hands"]
            h[567:1456, :7] *= 0.74
            np.testing.assert_array_equal(u, h)
            with self.assertRaises(Exception):
                transform(None, x, np.roll(u, 1, axis=0), row, config)

    def test_bin_supports_preserve_asymmetry(self):
        from bag import clearance

        # Upright, bottom resting on the bin floor.
        c = clearance(np.array([[0.0, 0.0, 0.154]]), np.eye(3)[None], [0.0, 0.0], 0.36)
        self.assertAlmostEqual(c["bag"]["wall_m"], 0.097)
        self.assertAlmostEqual(c["bag"]["floor_m"], 0)
        self.assertAlmostEqual(c["tie"]["rim_m"], 0.034)
        # Horizontal tie facing left, offset toward the opposite wall.
        r = np.array([[0.0, 0.0, -1], [0.0, 1, 0], [1.0, 0, 0]])[None]
        c = clearance(np.array([[0.03, 0.0, 0.093]]), r, [0.0, 0.0], 0.36)
        self.assertAlmostEqual(c["bag"]["wall_m"], 0.006)
        self.assertAlmostEqual(c["tie"]["wall_m"], 0.028)
        self.assertLess(c["frozen_wall_m"], 0)
        c = clearance(np.array([[0.04, 0.0, 0.093]]), r, [0.0, 0.0], 0.36)
        self.assertLess(c["bag"]["wall_m"], 0)

    def test_dip_and_curl_limits(self):
        from bag import treatment, transform

        day = ROOT / "experiments/2026-12/13"
        for key in ["dip12", "curl80", "audit80"]:
            c = treatment(key)
            p = day / c["parent"]
            with np.load(p / "input.npz") as z:
                b, h = z["body"], z["hands"]
                x, u = transform(model(p), b, h, read(p / "profile.json"), c)
                if key == "dip12":
                    np.testing.assert_array_equal(h, u)
                    self.assertEqual(set(np.where(x != b)[1]), {7, 10, 11, 13, 16, 17})
                    np.testing.assert_array_equal(x[:535], b[:535])
                    np.testing.assert_array_equal(x[695:], b[695:])
                else:
                    np.testing.assert_array_equal(b, x)
                    if key == "curl80":
                        h[567:1456, 3:7] *= 0.8
                    np.testing.assert_array_equal(h, u)

    def test_transfer_matches_original_recipe_and_episode_events(self):
        from phase_bag import BASE, compare, schedule

        day = ROOT / "experiments/2026-12/13"
        p = day / BASE
        compare(p, read(p / "profile.json"))
        for ep, expected in [(21, [553, 1411, 765, 1277]), (46, [435, 1295, 548, 1012])]:
            case = day / "20261213_2304_humano_replay" / f"cases/bag_episode{ep}"
            row = read(case / "profile.json")
            compare(case, row)
            e = row["events"]
            self.assertEqual([e[k] for k in ("close", "release", "start", "stop")], expected)
            with np.load(case / "input.npz") as z:
                h = z["hands"].copy()
            h[e["close"] + 40, 3] = 0
            with self.assertRaises(Exception):
                schedule(row, h)

    def test_release_diagnostic_is_separate(self):
        day = ROOT / "experiments/2026-12/13/20261213_2306_humano_replay/cases"
        for key, i, frames in [("spread06", 3, 20), ("spread12", 9, 0)]:
            p = day / f"bag_{key}" / f"try{i:02d}"
            a = read(p / "result.json")
            self.assertTrue(a["physical"])
            self.assertEqual(a["grip_review"]["opposed_over_bin_before_open"], frames)
            self.assertFalse(a["accepted"] or a["quality"])
            self.assertIsNone(read(p.parent / "done.json")["selected"])

    def test_placement_review(self):
        from delivery.placement_review import released_on_cue

        day = ROOT / "experiments/2026-12/13/20261213_2306_humano_replay/cases"
        case = day / "bag_spread06"
        row = read(case / "profile.json")
        good = read(case / "try03/result.json")
        self.assertTrue(released_on_cue(row, good))
        self.assertFalse(released_on_cue(row, dict(good, physical=False)))
        self.assertFalse(released_on_cue(row, dict(good, grip_review={})))
        self.assertFalse(released_on_cue(row, read(day / "bag_spread12/try09/result.json")))
        self.assertTrue(released_on_cue({"lane": "hiw_stereo"}, {}))
        self.assertFalse(
            released_on_cue(
                row, dict(good, grip_review=dict(good["grip_review"], last_opposed=1305))
            )
        )

    def test_motion_variants_preserve_controls(self):
        from mobile import Mobile

        day = ROOT / "experiments/2026-12/13"
        paths = [
            day / x
            for x in [
                "20261213_2310_humano_replay/cases/bag_right24",
                "20261213_2318_humano_replay/cases/bag_stride23",
                "20261213_2323_humano_replay/cases/bag_gain185",
                "20261213_2325_humano_replay/cases/bag_lateral12",
            ]
        ]
        self.assertEqual(len({sha(p / "input.npz") for p in paths}), 1)
        cfg = [read(p / "profile.json")["mobile"] for p in paths]
        self.assertEqual(cfg[1], dict(cfg[0], pose_ratio=0.23))
        self.assertEqual(cfg[2], dict(cfg[1], gain=1.85))
        self.assertEqual(cfg[3], dict(cfg[2], terminal_y=-0.12))
        m = model(paths[0])
        body = np.load(paths[0] / "input.npz")["body"]
        old, new = [Mobile(m, body, c) for c in cfg[2:]]
        shift = new.path - old.path
        np.testing.assert_array_equal(shift[:813], 0)
        np.testing.assert_array_equal(shift[:, 0], 0)
        np.testing.assert_allclose(shift[1002:, 1], -0.12)
        np.testing.assert_array_equal(new.local, old.local)

    def test_release_timing_is_only_control_change(self):
        from bag import treatment, transform

        day = ROOT / "experiments/2026-12/13"
        for key in ["ease04", "ease08"]:
            c = treatment(key)
            p = day / c["parent"]
            row = read(p / "profile.json")
            with np.load(p / "input.npz") as z:
                b, h = z["body"], z["hands"]
            x, u = transform(None, b, h, row, c)
            np.testing.assert_array_equal(b, x)
            release = row["events"]["release"]
            np.testing.assert_array_equal(h[:release], u[:release])
            np.testing.assert_array_equal(h[:, 7:], u[:, 7:])
            np.testing.assert_array_equal(
                h[release + c["value"] - 1 :], u[release + c["value"] - 1 :]
            )
            d = np.abs(u[release - 1 : release + c["value"], :7])
            self.assertTrue((np.diff(d, axis=0) <= 0).all())
            self.assertGreater(np.linalg.norm(d[1]), 0.0)
            self.assertEqual(np.linalg.norm(d[-1]), 0.0)

    def test_deposit_ik_reference_isolation(self):
        from bag import treatment, transform

        day = ROOT / "experiments/2026-12/13"
        for key in ["center75", "land60"]:
            c = treatment(key)
            p = day / c["parent"]
            row = read(p / "profile.json")
            with np.load(p / "input.npz") as z:
                b, h = z["body"], z["hands"]
            x, u = transform(model(p), b, h, row, c)
            np.testing.assert_array_equal(h, u)
            np.testing.assert_array_equal(x[:1166], b[:1166])
            np.testing.assert_array_equal(x[1390:], b[1390:])
            np.testing.assert_array_equal(x[:, :22], b[:, :22])
            np.testing.assert_array_equal(x[:, 29:], b[:, 29:])
            self.assertGreater(abs(x[1295] - b[1295]).max(), 0.02)

    def test_grasp_and_release_isolation(self):
        from bag import treatment, transform

        day = ROOT / "experiments/2026-12/13"
        for key in ["soft14", "separate1", "separate2"]:
            c = treatment(key)
            p = day / c["parent"]
            row = read(p / "profile.json")
            with np.load(p / "input.npz") as z:
                b, h = z["body"], z["hands"]
            x, u = transform(None, b, h, row, c)
            np.testing.assert_array_equal(x, b)
            np.testing.assert_array_equal(u[:, 7:], h[:, 7:])
            lo, hi = (428, 443) if key == "soft14" else (1295, 1298)
            np.testing.assert_array_equal(u[:lo], h[:lo])
            np.testing.assert_array_equal(u[hi:], h[hi:])
            self.assertTrue(np.any(u[lo:hi] != h[lo:hi]))
            if key.startswith("separate"):
                ids = slice(3, 7) if key == "separate1" else slice(0, 3)
                np.testing.assert_array_equal(u[lo:hi, ids], h[lo - 3 : lo, ids])

    def test_certified_bag_stays_in_review_with_tilt_warning(self):
        from tools.review_bag import review

        harness = Path(__file__).resolve().parents[1]
        entry = next(
            v
            for v in read(harness / "review_catalog.json")["new"]
            if v["experiment_id"] == "20261213_2346_humano_replay"
        )
        self.assertTrue(entry["proxy"] and entry["split"] == "review")
        self.assertFalse(entry["review"]["training_allowed"])
        self.assertFalse(
            any(
                item["sha"] == entry["sha"]
                for group in read(harness / "catalog.json").values()
                for item in group
            )
        )
        path = Path(entry["path"])
        root = Path(entry["root"])
        self.assertFalse((root / "train").exists())
        q = root / entry["dataset"] / f"data/chunk-000/episode_{entry['episode']:06}.parquet"
        bag = review(path, q)
        self.assertEqual(bag.pop("integration"), entry["integration"])
        self.assertEqual(bag, entry["review"]["bag"])
        self.assertEqual(bag["below_horizontal_intervals"], [[730, 1078]])
        self.assertAlmostEqual(bag["below_horizontal_s"], 6.96)
        self.assertTrue(bag["warning"] and bag["max_tilt_deg"] > 100)
        self.assertEqual(bag["opposed_before_open"], 20)
        self.assertGreater(bag["geometry"]["frozen_wall_m"], 0)
        self.assertLess(bag["geometry"]["drift_m"], 0.025)
        cert = read(path / "replay.json")
        self.assertTrue(cert["accepted"] and cert["publication_release"])
        self.assertTrue(all(cert["matched"].values()))
        self.assertEqual(cert["steps"], 5908)
        for name in ["video_sources", "comparison_video_sources"]:
            for v in read(path.parents[2] / (name + ".json")):
                self.assertEqual(sha(v["shallow"]), sha(v["path"]))
                self.assertEqual(sha(v["path"]), v["sha256"])
                self.assertEqual(int(v["nb_read_frames"]), entry["frames"])

    def test_actual_planner_windows_in_report(self):
        from runner import mode_summary

        day = ROOT / "experiments/2026-12/13"
        for exp, expected in [("2304", [(765, 1276), (548, 1011)]), ("2346", [(548, 1011)])]:
            rows = read(day / f"20261213_{exp}_humano_replay/experiment.json")["cases"]
            mode = mode_summary(rows)
            for start, stop in expected:
                self.assertIn(f"第 {start} 帧至第 {stop} 帧", mode)
            self.assertNotIn("740", mode)
            self.assertNotIn("mode1", mode)

    def test_cohort_split(self):
        import runpy

        group = runpy.run_path(str(Path(__file__).resolve().parents[1] / "flywheel"))["cohorts"]
        ids = [
            "hiw:8-11-avoid05-g78",
            "hiw:8-11-mobile175-g78",
            "dojo:H04-7",
            "hiw:8-11-avoid07-g78",
            "hiw:8-11-full115-g78",
        ]
        self.assertEqual(group(ids), [[ids[0], ids[3]], [ids[1]], [ids[2]], [ids[4]]])

    def test_release_proof(self):
        for suffix in ["1954", "1958", "2017", "2047"]:
            out = ROOT / ("exports/flywheel_v22_20261213_" + suffix)
            proof = read(out / "verification.json")
            for k, v in proof["files"].items():
                self.assertEqual(sha(out / k), v)
            self.assertTrue(
                all(
                    p["accepted"] and p["match"] and p["steps"] == 4 * p["frames"]
                    for p in proof["results"]
                )
            )
            self.assertEqual(len(proof["results"]), len(read(out / "index.json")))
            for item in read(out / "evidence.json"):
                self.assertEqual(sha(item["video"]["shallow"]), item["video"]["sha256"])


if __name__ == "__main__":
    unittest.main()
