"""Postprocess a closed queue. No simulation, dispatch or writes to historical records."""

import fcntl
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import now, read, require, sha
from autoqueue import atomic
import admission
from tools import bundle_efficiency, efficiency_report, write_efficiency_report
from tools.dataset import TrainingFrames


def extracted_check(folder, bundle):
    policy = admission.policy(read(folder / "campaign.json"))
    index_name = "physical.json" if policy == admission.PHYSICAL else "strict.json"
    archive = Path(bundle["file"])
    require(archive.parent == folder and sha(archive) == bundle["sha256"], "bundle hash")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=folder, check=True)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["tar", "-xzf", archive, "-C", td], check=True)
        base, = Path(td).iterdir()
        for key in ("new_" + index_name, "catalog.json", "summary.json", "trajectories.csv", "campaign.json"):
            require(sha(base / key) == sha(folder / key), "archive changed " + key)
        subprocess.run([sys.executable, "-B", base / "prepare_index.py"], check=True)
        ds = TrainingFrames(base / index_name)
        require(len(ds) == bundle["frames"] and len(ds.rows) == bundle["episodes"], "archive index")
        count = 0
        for i, row in enumerate(ds.rows):
            require(Path(row["root"]).is_relative_to(base / "packages"), "external dataset path")
            for j in [row["start"], (row["start"] + row["stop"]) // 2, row["stop"] - 1]:
                sample = ds[j]
                require(sample["flywheel_episode"] == i
                        and sample["action.motion_token"].shape == (64,)
                        and sample["observation.images.ego_view"].shape == (3, 360, 640),
                        "relocated frame mismatch")
                count += 1
    return count


def finalize(folder):
    from efficiency_queue import BOOT
    meta = read(folder / "campaign.json")
    require((folder / "finished.json").exists() and meta["boot"] == BOOT.read_text(),
            "first complete the campaign")
    require(not (folder / "delivery.json").exists(), "already delivered")
    event = dict(id=meta["id"], campaign_start=meta["start"], index_end=read(folder / "finished.json")["end"],
                 postprocessing_start=now(), simulation_s=0, physics_steps=0)
    start = time.monotonic()
    if not (folder / "bundle.json").exists():
        report = efficiency_report.build(folder, final=True)
        event["audit_s"] = time.monotonic() - start
        if report["total"]["admitted"] == 0:
            write_efficiency_report.build(folder)
            event.update(end=now(), admitted=0, relocated_reads=0, bundle=None)
            atomic(folder / "delivery.json", event)
            return
        bundle_efficiency.pack(folder)
    bundle = read(folder / "bundle.json")
    event["pack_s"] = bundle["seconds"]
    verify = time.monotonic()
    event["relocated_reads"] = extracted_check(folder, bundle)
    event["archive_check_s"] = time.monotonic() - verify
    write_efficiency_report.build(folder)
    for target in re.findall(r'\]\(([^)]+)\)', (folder / "REPORT.md").read_text()):
        if target != "delivery.json":
            require((folder / target).is_file(), "broken link " + target)
    index_name = "physical.json" if admission.policy(meta) == admission.PHYSICAL else "strict.json"
    names = [index_name, "new_" + index_name, "summary.json", "trajectories.csv", "trajectories.json",
             "datasets.csv", "REPORT.md", "video_sources.json", "timing.json", "bundle.json",
             "campaign.json", "baseline.json", "catalog.json", "SHA256SUMS"]
    names.extend(k for k in ("grail_sensitivity.json", "approved-plan.md", "report_sources/manifest.json")
                 if (folder / k).is_file())
    event.update(sha256={name: sha(folder / name) for name in names},
                 elapsed_including_delivery_s=time.monotonic() - meta["monotonic"],
                 postprocessing_s=time.monotonic() - start, end=now())
    event["within_budget"] = event["elapsed_including_delivery_s"] <= 10800
    atomic(folder / "delivery.json", event)
    print("Done", event["end"], event["elapsed_including_delivery_s"], flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    os.environ["HF_HUB_OFFLINE"] = "1"
    with (folder / "campaign.json").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finalize(folder)
