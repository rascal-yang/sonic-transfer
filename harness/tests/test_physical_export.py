"""Use a temporary copy of a saved case to test file handling. No physics or publication."""

import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "delivery")]
import efficiency_queue
from admission import PHYSICAL, apply
from delivery import package, verify
from tools import bundle_efficiency, physical_index
from tools.finish_efficiency import extracted_check

from sonic_transfer.common import ROOT, read, save, sha

FIXTURE = ROOT / "experiments/2026-12/14/20261214_1201_humano_replay/cases/grail_beer_5__000"


@unittest.skipUnless((FIXTURE / "try32/frames.npz").is_file(), "requires local GRAIL recording")
class TestExport(unittest.TestCase):
    def test_warned_trajectory_can_be_read_after_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            root = work / "test_fixture"
            case = root / "cases" / FIXTURE.name
            case.mkdir(parents=True)
            for name in ("profile.json", "scene.xml", "reference.npz", "done.json"):
                shutil.copyfile(FIXTURE / name, case / name)
            p = case / "try32"
            shutil.copytree(FIXTURE / p.name, p, ignore=shutil.ignore_patterns("comparison"))
            row = read(case / "profile.json")
            record = dict(
                cases=[row],
                pipeline={"admission": PHYSICAL},
                budget=dict(trajectory=dict(campaign="test", admission=PHYSICAL)),
            )
            save(root / "experiment.json", record)
            save(root / "execution_audit.json", {"passed": True})
            save(root / "simulation.json", {"status": [0]})
            save(root / "hashes.json", {str(HERE / "dynamics.py"): sha(HERE / "dynamics.py")})
            save(root / "contract.sha256", {"experiment.json": sha(root / "experiment.json")})
            # Inject a diagnostic on copies only. Do not run a simulator or certify new data.
            for name in ("result.json", "replay.json"):
                x = read(p / name)
                x.update(flags=["synthetic_warning"], quality=False, accepted=False)
                x["strict_precheck"]["issues"] = ["bottle.max_axis_error_rad"]
                apply(x, PHYSICAL)
                if name == "replay.json":
                    x["matched"]["admission"] = True
                save(p / name, x)
            dest = work / "test_package"
            package.package(root, dest)
            (item,) = read(dest / "index.json")
            simulated = read(p / "result.json")
            simulated["accepted"] = False
            with np.load(p / "frames.npz") as states, np.load(p / "start.npz") as start:
                with patch.object(verify, "simulate", return_value=(simulated, states, start)):
                    checked = verify.check(dest, item)
            self.assertTrue(checked["physical"] and checked["match"] and checked["accepted"])
            check = work / "test_mock_receipt"
            check.mkdir()
            save(check / "experiment.json", record)
            save(check / "contract.sha256", {"experiment.json": sha(check / "experiment.json")})
            save(
                check / "execution_audit.json",
                dict(results=[checked], published=str(dest), passed=True),
            )
            files = {str(f.relative_to(dest)): sha(f) for f in dest.rglob("*") if f.is_file()}
            save(
                dest / "verification.json",
                dict(experiment=str(check), results=[checked], files=files),
            )
            receipt = dict(
                verified=True,
                status="verified",
                root=str(root),
                selected=str(p),
                package=str(dest),
                verification=str(check),
                raw_sha=row["raw_sha"],
                source=row["source"],
                integration=checked["integration"],
                end="2000-01-01T00:00:00+08:00",
                deadline="2000-01-01T00:01:00+08:00",
            )
            library = work / "library"
            library.mkdir()
            for stage in (root, check):
                shutil.copyfile(FIXTURE.parents[1] / "runtime.json", stage / "runtime.json")
            save(library / "catalog.json", {})
            baseline = dict(
                train=[],
                frames=0,
                checks=read(HERE / "strict.json")["checks"],
                catalog_sha256=sha(library / "catalog.json"),
            )
            save(library / "strict.json", baseline)
            save(work / "baseline.json", baseline)
            t = time.monotonic()
            before = sha(work / "baseline.json")
            save(
                work / "campaign.json",
                dict(
                    admission=PHYSICAL,
                    initial_index=before,
                    monotonic=t,
                    deadline=t + 300,
                    hashes={},
                ),
            )
            (work / "campaign.sha256").write_text(sha(work / "campaign.json"))
            efficiency_queue.save_batch(work, "initial", [{"row": row}], {})
            with (
                patch.object(efficiency_queue, "HERE", library),
                patch("tools.efficiency_report.audit_job", return_value=receipt),
            ):
                physical_index.publish(work)
                with self.assertRaises(ValueError):
                    physical_index.publish(work)
            self.assertEqual(sha(library / "strict.json"), before)
            self.assertEqual(sha(library / "physical.json"), sha(work / "physical.json"))
            self.assertEqual(read(work / "finished.json")["admitted"], 1)
            (r,) = read(work / "physical.json")["train"]
            self.assertEqual(r["flags"], ["synthetic_warning"])
            shutil.copyfile(work / "physical.json", work / "new_physical.json")
            save(work / "summary.json", dict(end_to_end_checks=True))
            (work / "trajectories.csv").write_text("test fixture")
            bundle_efficiency.pack(work)
            self.assertEqual(extracted_check(work, read(work / "bundle.json")), 3)
