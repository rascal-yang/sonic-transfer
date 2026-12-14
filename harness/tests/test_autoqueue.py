"""Exercise event and budget logic without stepping the robot."""

import sys, time, os, json, tempfile, unittest, subprocess
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import autoqueue as q


class Queue(unittest.TestCase):
    def test_interleave(self):
        def rows(*keys):
            return dict(screened=[], selected=[dict(raw_sha=k) for k in keys])

        tasks = q.jobs_for(dict(a=rows(0, 1, 2), b=rows(3, 4), c=rows()))
        self.assertEqual([r["row"]["raw_sha"] for r in tasks], [0, 3, 1, 4, 2])
        with self.assertRaises(ValueError):
            q.jobs_for(dict(a=rows(1), b=rows(1)))

    def test_time_limit_is_shared_and_pinned(self):
        self.assertEqual(q.LIMIT, 600)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan.json"
            data = dict(
                limit_s=600, jobs=[dict(row=dict(raw_sha="x", selector="dojo:R02-19-transfer"))]
            )
            q.atomic(path, data)
            clock = dict(
                queue=str(path),
                queue_sha=q.sha(path),
                scheduler_sha=q.sha(Path(q.__file__)),
                job=0,
                seconds=600,
                start=2,
                deadline=602,
                raw_sha="x",
            )

            def bind(**kw):
                r = dict(
                    cases=[dict(raw_sha="x", name="dojo_R02-19-transfer")],
                    budget={},
                    purpose=dict(planned_changes=[], known_confounders=[]),
                )
                with patch.dict(os.environ, {q.CLOCK: json.dumps({**clock, **kw})}):
                    q.binding(r, [])
                return r["budget"]["trajectory"]

            with patch.object(q.time, "monotonic", return_value=601.99):
                self.assertEqual(bind(), clock)
                for change in [
                    dict(raw_sha="other"),
                    dict(seconds=601),
                    dict(deadline=603),
                    dict(queue_sha="wrong"),
                ]:
                    with self.assertRaises(ValueError):
                        bind(**change)
            with patch.object(q.time, "monotonic", return_value=602), self.assertRaises(ValueError):
                bind()

    def test_deadline_terminates_child_group(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            late = root / "late"
            script = f"import pathlib,time; time.sleep(1.3); pathlib.Path({str(late)!r}).touch()"
            parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{script!r}]); print('spawned',flush=True); time.sleep(10)"
            with self.assertRaises(TimeoutError):
                q.execute(
                    [sys.executable, "-c", parent],
                    root / "timeout.log",
                    os.environ.copy(),
                    time.monotonic() + 0.8,
                )
            self.assertIn("spawned", (root / "timeout.log").read_text())
            time.sleep(1.4)
            self.assertFalse(late.exists())

    def test_technical_not_search_failure(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "log"
            with self.assertRaises(TimeoutError):
                q.execute(["false"], f, {}, time.monotonic() - 1)
            self.assertFalse(f.exists())
            with self.assertRaises(subprocess.CalledProcessError):
                q.execute(["false"], f, {}, time.monotonic() + 3)
