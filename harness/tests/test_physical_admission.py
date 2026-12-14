"""Offline checks. No simulator steps, publications or changes to archived records."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import admission
import runner
from campaign import MATCH
from tools.dataset import TrainingFrames, validate
from tools.physical_index import append

from sonic_transfer.common import save, sha

P = admission.PHYSICAL


def trial():
    a = dict.fromkeys(MATCH, "sample")
    a.update(
        status="complete",
        frames=50,
        expected=50,
        steps=200,
        physical=True,
        quality=False,
        accepted=False,
        flags=["grip_peak"],
        deformation={},
        strict_precheck={"issues": ["bottle.max_axis_error_rad"]},
        carton_support={"warnings": ["terminal_carton_support"]},
    )
    return a


def certificate(a):
    return dict(a, exact=True, certified=True, matched=dict.fromkeys(a, True))


class TestPhysicalAdmission(unittest.TestCase):
    def test_warnings_do_not_block_certified_physical_action(self):
        a = trial()
        self.assertFalse(runner.publishable(a))
        self.assertFalse(admission.precheck_pass(a))
        admission.apply(a, P)
        self.assertTrue(runner.publishable(a))
        self.assertTrue(admission.precheck_pass(a))
        self.assertFalse(a["quality"])
        self.assertEqual(a["flags"], ["grip_peak"])
        self.assertTrue(admission.certified(a, certificate(a), P))
        self.assertFalse(admission.certified(a, certificate(a), "strict"))

    def test_failed_partial_and_truncated_trials_fail(self):
        for delta in (
            dict(physical=False),
            dict(status="fall_or_floor"),
            dict(frames=49),
            dict(steps=199),
        ):
            a = dict(trial(), **delta)
            admission.apply(a, P)
            self.assertFalse(runner.publishable(a))

    def test_exact_replay_is_still_mandatory(self):
        a = trial()
        admission.apply(a, P)
        for delta in (
            dict(token_sha="different"),
            dict(physical=False),
            dict(hand_sha="different"),
            dict(exact=False),
            dict(certified=False),
            dict(matched={"integration_sha": True}),
            dict(flags=[]),
            dict(strict_precheck={"issues": []}),
        ):
            self.assertFalse(admission.certified(a, dict(certificate(a), **delta), P))

    def test_contract_excludes_proxy_and_unbound_policy(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            target = p / "experiment.json"
            save(target, dict(pipeline={}))
            self.assertEqual(admission.frozen_policy(p), "strict")
            record = dict(
                pipeline=dict(admission=P),
                cases=[dict(task="can")],
                budget=dict(trajectory=dict(campaign="demo", admission=P)),
            )
            save(target, record)
            self.assertEqual(admission.frozen_policy(p), P)
            record["cases"][0]["proxy"] = True
            save(target, record)
            with self.assertRaises(ValueError):
                admission.frozen_policy(p)
            record["cases"][0]["proxy"] = False
            record["budget"]["trajectory"]["admission"] = "strict"
            save(target, record)
            with self.assertRaises(ValueError):
                admission.frozen_policy(p)
            with self.assertRaises(ValueError):
                admission.policy({"admission": "typo"})

    def test_empty_increment_has_zero_frames(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            save(folder / "catalog.json", {})
            from unittest.mock import patch

            baseline = dict(
                train=[], frames=0, checks={}, catalog_sha256=sha(folder / "catalog.json")
            )
            save(folder / "new_physical.json", append(baseline, []))
            with patch("tools.dataset.validate_reviewers"):
                reader = TrainingFrames(folder / "new_physical.json")
            self.assertEqual(len(reader), 0)
            with self.assertRaises(IndexError):
                reader[0]

    def test_reader_requires_matching_export_and_separate_policy(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            sample = dict(
                path="fixture",
                source="source",
                source_id="fixture",
                experiment_id="example",
                dataset="train/external/test",
                episode=0,
                frames=50,
                task="bottle",
                sha="sourcehash",
                split="train",
                proxy=False,
            )
            save(p / "index.json", [sample])
            result = dict(
                accepted=True,
                physical=True,
                admission=P,
                match=True,
                integration="abc",
                steps=200,
                experiment="example",
                dataset=sample["dataset"],
                frames=50,
                episode=0,
            )
            files = {
                "index.json": sha(p / "index.json"),
                sample["dataset"] + "/data/chunk-000/episode_000000.parquet": "data",
                sample["dataset"]
                + "/videos/chunk-000/observation.images.ego_view/episode_000000.mp4": "video",
            }
            receipt = p / "verification.json"
            save(receipt, dict(results=[result], files=files))
            row = dict(
                sample,
                admission=P,
                flags=["grip_peak"],
                measured_hand=True,
                root=td,
                integration="abc",
                source_sha256="sourcehash",
                parquet_sha256="data",
                video_sha256="video",
                verification_sha256=sha(receipt),
            )
            baseline = dict(train=[], frames=0, checks={}, catalog_sha256="fixture")
            added = append(baseline, [row])
            self.assertFalse(baseline["train"])
            validate(added["train"], 50, physical=True)
            with self.assertRaises(ValueError):
                validate(added["train"], 50)
            with self.assertRaises(ValueError):
                validate(append(added, [row])["train"], 100, physical=True)
            for key in ("physical", "accepted", "match"):
                save(receipt, dict(results=[dict(result, **{key: False})], files=files))
                with self.assertRaises(ValueError):
                    validate(added["train"], 50, physical=True)
                added["train"][0]["verification_sha256"] = sha(receipt)
                with self.assertRaises(ValueError):
                    validate(added["train"], 50, physical=True)
